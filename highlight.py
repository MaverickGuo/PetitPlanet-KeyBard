"""精修：从映射结果里挑"最好认"的一段（通常是副歌），以及输出去掉前奏空白的整首版。

挑段落的依据：
  - 重复度：这段旋律（音程 + 时值的 4-gram）在全曲其他位置出现得越多越像副歌，听众越容易认出来
  - 映射质量：这段里音级能直接对上的比例、段内换调次数（越少越好）
  - 长度控制在 [min_len, max_len] 秒，从乐句开头起、在乐句结尾止

用法:
  python highlight.py out/<歌名>/best/mapped.json [--min-len 25] [--max-len 45]
输出（同目录下）:
  highlight/  score.txt  keys.csv  preview.wav  info.json   ——精华片段，时间从 0.5s 开始
  full/       score.txt  keys.csv  preview.wav              ——整首，去掉开头空白
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

from map_to_keys import synth


def ngrams(ev, n=4):
    """音程 + 粗量化时值比 的 n-gram，用来找重复的旋律。"""
    toks = []
    for a, b in zip(ev[:-1], ev[1:]):
        iv = b["orig_midi"] - a["orig_midi"]
        da = a["offset"] - a["onset"]
        db = b["offset"] - b["onset"]
        r = int(np.clip(np.round(np.log2(max(db, 0.05) / max(da, 0.05))), -2, 2))
        toks.append((iv, r))
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def repetition_curve(f0_path, tuning, win=4.0, step=0.5, tol=1.0, min_cover=0.5, min_lag=6.0):
    """f0 -> 每 step 秒一个点，统计以该点开始的 win 秒旋律在全曲其他位置（相距 >= min_lag 秒）匹配上几次。
    匹配：两段都有声的帧里，减去各自中位音高后差 < tol 半音的帧占比 >= 70%（允许整体移调）。"""
    z = np.load(f0_path)
    hop = float(z["hop"])
    t0 = float(z["start"]) if "start" in z.files else 0.0
    v = (z["conf"] > 0.5) & (z["db"] > -40) & (z["f0"] > 0)
    mid = np.where(v, librosa.hz_to_midi(np.maximum(z["f0"], 1e-3)) - tuning, np.nan)
    # 降采样到 50ms
    k = max(1, int(round(0.05 / hop)))
    n = len(mid) // k
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        mm = np.nanmedian(mid[: n * k].reshape(n, k), axis=1) if n else np.array([])
    W, S, L = int(win / 0.05), int(step / 0.05), int(min_lag / 0.05)
    starts = list(range(0, max(n - W, 0), S))
    segs = []
    for s in starts:
        x = mm[s:s + W]
        ok = ~np.isnan(x)
        # 有效帧够多、而且旋律有起伏（标准差 >= 1 半音）才参与匹配；平直的长音段会和任何平直段"匹配"
        segs.append((x - np.nanmedian(x), ok) if ok.mean() >= min_cover and np.nanstd(x) >= 1.0 else None)
    counts = np.zeros(len(starts))
    for i, a in enumerate(segs):
        if a is None:
            continue
        for j in range(i + L // S, len(segs)):
            b = segs[j]
            if b is None:
                continue
            both = a[1] & b[1]
            if both.sum() < W * 0.4:
                continue
            if np.mean(np.abs(a[0][both] - b[0][both]) < tol) >= 0.7:
                counts[i] += 1
                counts[j] += 1
    return t0 + np.array(starts) * 0.05, counts


def write_outputs(ev, targets, out_dir, shift, beat, hold, label_note):
    out_dir.mkdir(exist_ok=True)
    # 简谱：一行一句
    lines, cur, cur_p, t0 = [], [], None, None
    for e in ev:
        if e["phrase"] != cur_p and cur:
            lines.append(f"[{t0 - shift:6.2f}s  移调{cur_t:+3d}] " + " ".join(cur))
            cur = []
        if not cur:
            t0, cur_t = e["onset"], e["transpose"]
        cur_p = e["phrase"]
        n_ext = max(0, int(round((e["offset"] - e["onset"]) / beat)) - 1) if hold == "sustain" else len(e["presses"]) - 1
        cur.append(e["label"] + " -" * n_ext)
    if cur:
        lines.append(f"[{t0 - shift:6.2f}s  移调{cur_t:+3d}] " + " ".join(cur))
    (out_dir / "score.txt").write_text(f"# {label_note}\n# 一拍约 {beat:.2f}s；'-' 表示延长\n" + "\n".join(lines) + "\n")
    with open(out_dir / "keys.csv", "w") as f:
        f.write("press,release,key,label\n")
        for e in ev:
            for j, tp in enumerate(e["presses"]):
                rl = min(e["presses"][j + 1] - 0.03, e["release"]) if j + 1 < len(e["presses"]) else e["release"]
                f.write(f"{tp - shift:.3f},{rl - shift:.3f},{e['key']},{e['label']}\n")
    events = []
    for e in ev:
        q = targets[e["target"]]
        ps = e["presses"]
        for j, tp in enumerate(ps):
            end = ps[j + 1] - 0.03 if j + 1 < len(ps) else e["release"]
            events.append((tp - shift, end - shift, q))
    sr = 22050
    y = synth(events, sr, timbre="flute" if hold == "sustain" else "pluck")
    sf.write(out_dir / "preview.wav", y / (np.abs(y).max() + 1e-6) * 0.9, sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mapped_json")
    ap.add_argument("--min-len", type=float, default=25)
    ap.add_argument("--max-len", type=float, default=45)
    args = ap.parse_args()

    p = Path(args.mapped_json)
    m = json.load(open(p))
    ev = m["events"]
    targets = {n: int(librosa.note_to_midi(n)) for n in m["targets"]}
    beat = m.get("beat_sec", 0.5)
    hold = m.get("hold", "sustain")

    # 重复度：用原人声逐帧音高曲线做自相似，得到每个音在全曲其他地方"再出现过几次"
    rep_t, rep_v = repetition_curve(p.parent.parent / "f0.npz", m["tuning_cents"] / 100)
    rep = np.interp([e["onset"] for e in ev], rep_t, rep_v)

    exact = np.array([abs(((e["orig_midi"] + e["transpose"] - targets[e["target"]]) + 6) % 12 - 6) < 0.5 for e in ev])
    starts = [i for i in range(len(ev)) if i == 0 or ev[i]["phrase"] != ev[i - 1]["phrase"]]
    ends = [i for i in range(len(ev)) if i == len(ev) - 1 or ev[i]["phrase"] != ev[i + 1]["phrase"]]

    best = None
    for a in starts:
        for b in ends:
            if b < a:
                continue
            L = ev[b]["offset"] - ev[a]["onset"]
            if L < args.min_len or L > args.max_len:
                continue
            seg = slice(a, b + 1)
            tps = [ev[i]["transpose"] for i in range(a, b + 1)]
            sw = sum(1 for x, y in zip(tps[:-1], tps[1:]) if x != y)
            d = np.array([ev[i]["offset"] - ev[i]["onset"] for i in range(a, b + 1)])
            # 有效旋律占比（段内不要太多空白）
            fill = d.sum() / L
            s = (1.0 * np.mean(np.minimum(rep[seg], 3)) / 3      # 重复度（封顶 3 次）
                 + 1.0 * np.average(exact[seg], weights=d)        # 音级对得上
                 + 0.5 * fill                                     # 不要太空
                 - 0.15 * sw)                                     # 段内换调
            if best is None or s > best[0]:
                best = (s, a, b, sw, float(np.mean(rep[seg])), float(np.average(exact[seg], weights=d)), fill)

    name = p.parent.parent.name
    full_shift = ev[0]["onset"] - 0.5
    write_outputs(ev, targets, p.parent / "full", full_shift, beat, hold, f"{name}（整首）")
    if best is None:
        print(f"[highlight] 找不到 {args.min_len}-{args.max_len}s 的段落：{name}")
        return
    s, a, b, sw, r, ex, fill = best
    seg_ev = ev[a:b + 1]
    shift = seg_ev[0]["onset"] - 0.5
    write_outputs(seg_ev, targets, p.parent / "highlight", shift, beat, hold,
                  f"{name}（精华片段：原曲 {seg_ev[0]['onset']:.1f}s - {seg_ev[-1]['offset']:.1f}s）")
    info = {"start": seg_ev[0]["onset"], "end": seg_ev[-1]["offset"], "n_notes": len(seg_ev),
            "switches": sw, "repeat": round(r, 2), "exact": round(ex, 3), "fill": round(fill, 2)}
    json.dump(info, open(p.parent / "highlight" / "info.json", "w"), indent=1)
    print(f"[highlight] {info['start']:6.1f}-{info['end']:6.1f}s  {len(seg_ev)} 音  换调 {sw}  "
          f"重复度 {r:.1f}  音级对上 {ex:.0%}  {name}")


if __name__ == "__main__":
    main()
