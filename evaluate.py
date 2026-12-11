"""不靠人耳，自动评估映射结果的质量。

参考答案：extract_melody.py 保存的原人声逐帧音高（f0.npz）。
被评估的：map_to_keys.py 输出的 mapped.json（每个音的按下/松开时间、映射到的音、所在乐句的移调量）。

三组指标：
  连贯   voicing_recall  原曲在唱的时间里，映射旋律也在发声的比例（越高越好）
         gaps_per_min    映射旋律里 0.05~0.35s 的短缝，加上原曲连续在唱却断开的长缝，每分钟个数（越低越好）
         frag_frac       碎片占比：A-B-A 型抖动（短音夹在两个同音之间，多半是颤音被切开）+ 短于 0.08s 的滑音碎屑（越低越好）
         onset_recall    转音保留：原始扒谱里"真的音"（去掉碎片后）有多少在映射结果里还有对应的按键（越高越好）
  像不像 chroma_acc      两者都在发声时，扣掉该句移调后音级对上的帧比例（越高越好）
         interval_match  乐句内相邻音的音程和原曲一致的比例（越高越好）
         direction_match 乐句内相邻音的走向（上/下/平）和原曲一致的比例（越高越好）
  跳变   boundary_err    乐句衔接处映射音程与原音程之差的平均值，半音（越低越好）
         extra_leaps_pm  原曲没有大跳、映射却跳了 > 5 个半音的次数 / 分钟（越低越好）

用法:
  python evaluate.py out/<歌名>/sustain/mapped.json [更多 mapped.json ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import librosa


def pc_signed(x):
    return (x + 6) % 12 - 6


def evaluate(mapped_path):
    mapped_path = Path(mapped_path)
    m = json.load(open(mapped_path))
    z = np.load(mapped_path.parent.parent / "f0.npz")
    hop = float(z["hop"])
    t0 = float(z["start"]) if "start" in z else 0.0
    f0, conf, db = z["f0"], z["conf"], z["db"]
    tuning = m["tuning_cents"] / 100.0
    targets_midi = {n: int(librosa.note_to_midi(n)) for n in m["targets"]}
    ev = m["events"]

    ref_v = (conf > 0.5) & (db > -40) & (f0 > 0)
    ref_m = np.where(ref_v, librosa.hz_to_midi(np.maximum(f0, 1e-3)) - tuning, np.nan)
    n_fr = len(f0)

    # 映射旋律逐帧：发声中的音高 + 该音的移调量
    out_m = np.full(n_fr, np.nan)
    out_t = np.zeros(n_fr)
    sounding = np.zeros(n_fr, dtype=bool)
    for e in ev:
        q = targets_midi[e["target"]]
        a = int(round((e["presses"][0] - t0) / hop))
        b = int(round((e["release"] - t0) / hop))
        a, b = max(a, 0), min(b, n_fr)
        out_m[a:b] = q
        out_t[a:b] = e["transpose"]
        sounding[a:b] = True

    both = ref_v & sounding
    voicing_recall = both.sum() / max(ref_v.sum(), 1)
    err = np.abs(pc_signed(out_m[both] - (ref_m[both] + out_t[both])))
    chroma_acc = float(np.mean(err < 0.5)) if both.any() else 0.0

    # 缝隙：相邻两个音之间映射静音 >= 50ms，而原曲在这段里 80% 以上的帧在唱
    gaps = 0
    for e1, e2 in zip(ev[:-1], ev[1:]):
        g0, g1 = e1["release"], e2["presses"][0]
        if g1 - g0 < 0.05:
            continue
        a = int(round((g0 - t0) / hop))
        b = int(round((g1 - t0) / hop))
        # 0.05~0.35s 的短缝听起来就是"断了一下"（唱歌时辅音、换气处音高本来就提取不到，不能拿 f0 判断）；
        # 更长的停顿只有原曲确实连续在唱才算
        if g1 - g0 < 0.35 or (b > a and np.mean(ref_v[a:b]) > 0.8):
            gaps += 1
    total_min = (ev[-1]["release"] - ev[0]["presses"][0]) / 60
    gaps_per_min = gaps / max(total_min, 1e-6)

    # 碎片：映射序列里的 A-B-A 抖动和极短碎屑
    seq = [(e["presses"][0], e["release"], targets_midi[e["target"]]) for e in ev]
    frag_frac = float(np.mean(fragment_mask(seq))) if seq else 0.0

    # 转音保留：原始音符（去掉碎片）里，有多少在映射结果中 60ms 内有一次按键
    raw = json.load(open(mapped_path.parent.parent / "notes.json"))
    rseq = [(n["onset"], n["offset"], n["pitch"]) for n in raw]
    real = [s for s, f in zip(rseq, fragment_mask(rseq)) if not f]
    press_t = np.array(sorted(p for e in ev for p in e["presses"]))
    hits = 0
    for s in real:
        k = np.searchsorted(press_t, s[0])
        near = [abs(press_t[j] - s[0]) for j in (k - 1, k) if 0 <= j < len(press_t)]
        hits += bool(near) and min(near) <= 0.06
    onset_recall = hits / max(len(real), 1)

    # 音程 / 走向：乐句内相邻音
    im, dm, nin = 0, 0, 0
    bnd = []
    leaps = 0
    for e1, e2 in zip(ev[:-1], ev[1:]):
        I = e2["orig_midi"] - e1["orig_midi"]
        M = targets_midi[e2["target"]] - targets_midi[e1["target"]]
        if abs(M) > 5 and abs(I) <= 5:
            leaps += 1
        if e1["phrase"] == e2["phrase"]:
            nin += 1
            im += (M == I)
            dm += (np.sign(M) == np.sign(I))
        else:
            # 只计衔接紧密的乐句边界（停顿 < 1.5s），长停顿后换个音区听不出来
            if e2["presses"][0] - e1["release"] < 1.5:
                bnd.append(abs(M - I))
    res = {
        "voicing_recall": voicing_recall,
        "gaps_per_min": gaps_per_min,
        "frag_frac": frag_frac,
        "onset_recall": onset_recall,
        "chroma_acc": chroma_acc,
        "interval_match": im / max(nin, 1),
        "direction_match": dm / max(nin, 1),
        "boundary_err": float(np.mean(bnd)) if bnd else 0.0,
        "extra_leaps_pm": leaps / max(total_min, 1e-6),
        "n_notes": len(ev),
        "n_switch": sum(1 for a, b in zip(m["phrase_transpose"][:-1], m["phrase_transpose"][1:]) if a != b),
    }
    res["score"] = score(res)
    return res


def fragment_mask(seq, aba_max=0.15, sliver=0.08, max_gap=0.05):
    """seq: [(onset, offset, midi)]。标出碎片：A-B-A 抖动的 B，以及短于 sliver 的碎屑。
    快速转音（一串方向一致的短音）不算碎片。"""
    n = len(seq)
    mask = [False] * n
    for i, (a, b, p) in enumerate(seq):
        d = b - a
        if d < sliver:
            mask[i] = True
            continue
        if 0 < i < n - 1 and d < aba_max:
            pa, pn = round(seq[i - 1][2]), round(seq[i + 1][2])
            close = a - seq[i - 1][1] < max_gap and seq[i + 1][0] - b < max_gap
            if close and pa == pn != round(p) and abs(round(p) - pa) <= 2:
                mask[i] = True
    return mask


def score(r):
    """合成一个总分（0~100 左右，越高越好）。权重是经验值，可以按听感调。"""
    s = (25 * r["voicing_recall"] + 25 * r["chroma_acc"]
         + 10 * r["interval_match"] + 10 * r["direction_match"]
         + 10 * (1 - r["frag_frac"]) + 20 * r["onset_recall"])
    s -= 0.5 * r["gaps_per_min"]          # 每分钟每个多余缝隙扣 0.5
    s -= 2.0 * r["boundary_err"]          # 衔接处每错 1 个半音扣 2
    s -= 1.0 * r["extra_leaps_pm"]        # 每分钟每个多余大跳扣 1
    return s


FMT = [("score", "{:.1f}"), ("voicing_recall", "{:.0%}"), ("gaps_per_min", "{:.1f}"),
       ("frag_frac", "{:.0%}"), ("onset_recall", "{:.0%}"), ("chroma_acc", "{:.0%}"), ("interval_match", "{:.0%}"),
       ("direction_match", "{:.0%}"), ("boundary_err", "{:.2f}"), ("extra_leaps_pm", "{:.1f}"),
       ("n_notes", "{}"), ("n_switch", "{}")]


def main():
    rows = [(p, evaluate(p)) for p in sys.argv[1:]]
    w = max(len(Path(p).parent.name) for p, _ in rows)
    print(" " * (w + 2) + " ".join(f"{k:>15}" for k, _ in FMT))
    for p, r in rows:
        print(f"{Path(p).parent.name:<{w}}  " + " ".join(f"{f.format(r[k]):>15}" for k, f in FMT))


if __name__ == "__main__":
    main()
