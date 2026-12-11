"""第二步：把扒出来的旋律映射到任意有限音集（比如游戏里只有 do re mi fa so la ti 七个键）。

做法：
  1. 估计整体音准偏差（录音可能不是 A=440），先校正。
  2. 枚举整体移调量 t；对每个 t 用 Viterbi 给每个音符挑一个可用音：
       发射代价 = 音级距离（按八度折叠）+ 跨八度的小惩罚
       转移代价 = 原旋律音程与映射后音程的差 + 走向（上行/下行）反了的惩罚
     这样即使可用音只有一个八度，旋律的起伏也尽量保留。
  3. 选总代价最小的 t，输出按键序列、简谱文本、MIDI 和试听 wav。

用法:
  python map_to_keys.py out/<歌名>/notes.json                      # 默认：游戏的 7 键 1-7
  python map_to_keys.py notes.json --notes "C4 D4 E4 G4 A4 C5" --keys "a s d f g h"
  python map_to_keys.py notes.json --notes "C4 D4 E4 F4 G4 A4 B4 C5 D5 E5 F5 G5 A5 B5" --keys "..."  # 两个八度
"""
import argparse
import json
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

GAME7 = {
    "notes": "C4 D4 E4 F4 G4 A4 B4",
    "keys": "A S D F J K L",
    "labels": "1 2 3 4 5 6 7",
}


def pc_signed(x):
    """把半音差折叠到 [-6, 6)。"""
    return (x + 6) % 12 - 6


def estimate_tuning(notes):
    p = np.array([n["pitch"] for n in notes])
    w = np.array([n["offset"] - n["onset"] for n in notes])
    frac = p - np.round(p)
    # 圆周平均，避免 ±0.5 边界问题
    ang = np.angle(np.sum(w * np.exp(2j * np.pi * frac)))
    return ang / (2 * np.pi)


def viterbi_map(pitch, dur, gaps, targets, t, w):
    """给定移调 t，求每个音符映射到 targets 的最优下标序列与总代价。"""
    n, m = len(pitch), len(targets)
    q = np.asarray(targets, dtype=float)
    shifted = pitch + t
    diff = shifted[:, None] - q[None, :]                 # (n, m)
    pcd = np.abs(pc_signed(diff))                         # 音级距离 0..6
    octs = np.abs(np.round((diff - pc_signed(diff)) / 12))  # 需要折叠几个八度
    dw = np.sqrt(np.clip(dur, 0.05, 2.0))[:, None]
    emit = dw * (w["pc"] * pcd ** 2 + w["oct"] * octs)

    cost = emit[0].copy()
    back = np.zeros((n, m), dtype=int)
    for i in range(1, n):
        I = pitch[i] - pitch[i - 1]                       # 原音程（已校正音准，取整前）
        I = np.round(I)
        M = q[None, :] - q[:, None]                       # (prev, cur) 映射后音程
        trans = w["int"] * np.minimum(np.abs(M - I), 7)
        trans += w["dir"] * (np.sign(M) != np.sign(I))
        # 乐句之间（停顿长）的音程约束放松
        trans *= 1.0 if gaps[i] < 0.4 else 0.3
        tot = cost[:, None] + trans
        back[i] = np.argmin(tot, axis=0)
        cost = tot[back[i], np.arange(m)] + emit[i]
    idx = np.zeros(n, dtype=int)
    idx[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        idx[i - 1] = back[i, idx[i]]
    exact = (pcd[np.arange(n), idx] < 0.5)
    return idx, float(cost.min()), float(np.sum(dur * exact) / np.sum(dur))


def merge_short(notes, max_dur, max_int, max_gap=0.12, sliver=0.08):
    """只合并"碎片"，保留快速转音：
      - A-B-A 抖动：B 短于 max_dur，两边是同一个音、B 和它相差不超过 max_int 半音（颤音被切开）-> A、B、A 并成一个长音
      - 碎屑：短于 sliver 秒、和相邻音相差不超过 max_int 半音（滑音的过渡帧）-> 并进更长的邻居
    一串方向一致的短音（转音）不会被并掉。"""
    if max_dur <= 0:
        return notes
    ns = [dict(n) for n in notes]

    def close(i, j):
        a, b = (i, j) if i < j else (j, i)
        return ns[b]["onset"] - ns[a]["offset"] < max_gap

    changed = True
    while changed:
        changed = False
        for i, n in enumerate(ns):
            d = n["offset"] - n["onset"]
            # A-B-A
            if 0 < i < len(ns) - 1 and d < max_dur and close(i - 1, i) and close(i, i + 1):
                pa, pn, pb = round(ns[i - 1]["pitch"]), round(ns[i + 1]["pitch"]), round(n["pitch"])
                if pa == pn != pb and abs(pb - pa) <= max_int:
                    ns[i - 1]["offset"] = ns[i + 1]["offset"]
                    del ns[i:i + 2]
                    changed = True
                    break
            # 碎屑
            if d < sliver:
                cands = [j for j in (i - 1, i + 1) if 0 <= j < len(ns) and close(i, j)
                         and abs(n["pitch"] - ns[j]["pitch"]) <= max_int + 0.5]
                if cands:
                    j = max(cands, key=lambda k: ns[k]["offset"] - ns[k]["onset"])
                    ns[j]["onset"] = min(ns[j]["onset"], n["onset"])
                    ns[j]["offset"] = max(ns[j]["offset"], n["offset"])
                    del ns[i]
                    changed = True
                    break
    return ns

def beat_grid(y, sr, seg_start, sub):
    """估节拍，返回（细分后的拍点时间，单位拍长）。没有原曲音频时退回 0.5s 一拍。"""
    if y is None:
        return None, 0.5 / sub
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beats = np.asarray(beats) + seg_start
    if len(beats) < 4:
        return None, 0.5 / sub
    ib = float(np.median(np.diff(beats)))
    # 细分（sub=2 半拍），并向两端外推一点
    g = [beats[0] - ib + j * ib / sub for j in range(sub)]
    for b0, b1 in zip(beats[:-1], beats[1:]):
        g += [b0 + (b1 - b0) * j / sub for j in range(sub)]
    g += [beats[-1] + j * ib / sub for j in range(sub * 4)]
    return np.array(g), ib / sub


def hold_presses(onset, offset, grid, unit, mode, hold_min):
    """长音的按键时刻。repeat：音符持续超过 hold_min 个单位时，在之后落在拍点上的位置再按同一个键。"""
    presses = [onset]
    if mode != "repeat" or offset - onset < hold_min * unit:
        return presses
    if grid is not None:
        cand = grid[(grid > onset + 0.75 * unit) & (grid < offset - 0.3 * unit)]
    else:
        cand = np.arange(onset + unit, offset - 0.3 * unit, unit)
    last = onset
    for c in cand:
        if c - last >= 0.75 * unit:
            presses.append(float(c))
            last = c
    return presses


def synth(events, sr=22050, total=None, timbre="pluck"):
    """试听用合成：pluck=拨弦（按一下就衰减），flute=笛子（按住期间持续发声，松开收尾）。"""
    total = total or (max(e[1] for e in events) + 1.0)
    out = np.zeros(int(total * sr), dtype=np.float32)
    prev_end = -1.0
    for on, off, midi in sorted(events):
        legato = on - prev_end < 0.01
        prev_end = off
        f = librosa.midi_to_hz(midi)
        hold = max(off - on, 0.08)
        L = int(hold * sr) + int(0.25 * sr)
        tt = np.arange(L) / sr
        if timbre == "flute":
            # 起音 40ms，按住期间保持（带一点颤音），松开后 80ms 收尾
            att = 0.01 if legato else 0.04
            env = np.minimum(1, tt / att) * np.where(tt < hold, 1.0, np.exp(-(tt - hold) / 0.06))
            vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * tt) * np.minimum(1, tt / 0.3)
            ph = 2 * np.pi * f * np.cumsum(vib) / sr
            tone = (np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)) * env * 0.8
        else:
            env = np.exp(-tt * 4.0) * np.minimum(1, tt * 200)
            tone = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(4 * np.pi * f * tt)
                    + 0.15 * np.sin(6 * np.pi * f * tt)) * env
        a = int(on * sr)
        b = min(len(out), a + L)
        out[a:b] += 0.3 * tone[: b - a].astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes_json")
    ap.add_argument("--notes", default=GAME7["notes"], help="可用音，空格分隔，如 'C4 D4 E4'")
    ap.add_argument("--keys", default=GAME7["keys"], help="对应按键")
    ap.add_argument("--labels", default=None, help="显示名（默认：游戏 7 键用 1-7，其他用音名）")
    ap.add_argument("--mix", default=None, help="可选：原曲音频，生成 '原曲+映射旋律' 的对比试听")
    ap.add_argument("--mode", default="phrase", choices=["phrase", "global"],
                    help="phrase: 每个乐句单独选移调；global: 全曲一个移调")
    ap.add_argument("--phrase-gap", type=float, default=0.5, help="停顿超过多少秒算新乐句")
    ap.add_argument("--max-phrase", type=float, default=8.0,
                    help="乐句最长多少秒，更长的在内部最大停顿处切开")
    ap.add_argument("--merge-short", type=float, default=0.15,
                    help="A-B-A 抖动中间那个音短于多少秒就并掉（颤音碎片）；0=不并")
    ap.add_argument("--merge-interval", type=float, default=2,
                    help="碎音和相邻音相差不超过多少半音才并")
    ap.add_argument("--legato-gap", type=float, default=0.35,
                    help="两个音之间的缝小于多少秒就连起来（前一个音延到下一个音开始）；0=不连")
    ap.add_argument("--w-boundary", type=float, default=2.0,
                    help="乐句衔接处音程差的代价权重")
    ap.add_argument("--switch-cost", type=float, default=3.0,
                    help="乐句之间换调的代价；0=完全独立，越大越倾向全曲同一个调")
    ap.add_argument("--no-mix-preview", action="store_true",
                    help="不生成 原曲+旋律 的对比试听（--mix 只用来估节拍）")
    ap.add_argument("--hold", default="repeat", choices=["repeat", "sustain"],
                    help="长音：repeat=拨弦类，按一下响一下，长音按拍子重复按；"
                         "sustain=笛子类，按住一直响，长音按住到结束再松开")
    ap.add_argument("--tag", default=None, help="输出子目录名，默认用长音模式名（repeat/sustain）")
    ap.add_argument("--hold-sub", type=int, default=1, help="重复按键的密度：1=每拍，2=每半拍")
    ap.add_argument("--hold-min", type=float, default=1.5, help="超过多少个单位（拍/半拍）算长音")
    ap.add_argument("--w-pc", type=float, default=4.0)
    ap.add_argument("--w-oct", type=float, default=1.5)
    ap.add_argument("--w-int", type=float, default=1.0)
    ap.add_argument("--w-dir", type=float, default=3.0)
    args = ap.parse_args()

    note_names = args.notes.split()
    keys = args.keys.split()
    assert len(keys) == len(note_names), "--keys 和 --notes 数量要一致"
    if args.labels:
        labels = args.labels.split()
    elif args.notes == GAME7["notes"]:
        labels = GAME7["labels"].split()
    else:
        labels = note_names
    targets = [int(librosa.note_to_midi(x)) for x in note_names]

    notes = json.load(open(args.notes_json))
    if not notes:
        raise SystemExit("没有音符")
    n_raw = len(notes)
    notes = merge_short(notes, args.merge_short, args.merge_interval)
    tuning = estimate_tuning(notes)
    pitch = np.array([n["pitch"] for n in notes]) - tuning
    on = np.array([n["onset"] for n in notes])
    off = np.array([n["offset"] for n in notes])
    dur = off - on
    gaps = np.concatenate([[1.0], on[1:] - off[:-1]])

    w = {"pc": args.w_pc, "oct": args.w_oct, "int": args.w_int, "dir": args.w_dir}
    rp = np.round(pitch)

    # 切乐句：停顿超过 phrase_gap 就断开；global 模式下整首当一句
    if args.mode == "global":
        bounds = [0, len(rp)]
    else:
        bounds = [0] + [i for i in range(1, len(rp)) if gaps[i] > args.phrase_gap] + [len(rp)]
    phrases = list(zip(bounds[:-1], bounds[1:]))

    # 太长的乐句（唱得很密、没有明显停顿）在内部最大的停顿处继续二分，直到不超过 max_phrase 秒
    def split_long(a, b):
        if args.mode == "global" or b - a < 8 or off[b - 1] - on[a] <= args.max_phrase:
            return [(a, b)]
        lo, hi = a + (b - a) // 4, b - (b - a) // 4      # 只在中间一半里找切点，避免切出碎句
        c = lo + int(np.argmax(gaps[lo:hi + 1]))
        c = min(max(c, a + 1), b - 1)
        return split_long(a, c) + split_long(c, b)
    phrases = [x for a, b in phrases for x in split_long(a, b)]

    # 移调候选：让整体中位数落在可用音区附近，左右各一个八度
    center = int(round(np.mean(targets) - np.median(rp)))
    T = list(range(center - 12, center + 13))

    # 每个乐句、每个移调量各跑一次内层 Viterbi
    table = []  # table[p][j] = (cost, idx, hit)
    for a, b in phrases:
        g = gaps[a:b].copy()
        g[0] = 1.0
        row = [viterbi_map(rp[a:b], dur[a:b], g, targets, t, w) for t in T]
        table.append(row)

    # 外层 DP：乐句之间换调要付 switch_cost（按乐句时长归一化前的绝对代价）
    lam = 0.0 if args.mode == "global" else args.switch_cost
    P, J = len(phrases), len(T)
    acc = np.array([table[0][j][1] for j in range(J)])
    back = np.zeros((P, J), dtype=int)
    for p in range(1, P):
        cur = np.array([table[p][j][1] for j in range(J)])
        trans = lam * (np.arange(J)[:, None] != np.arange(J)[None, :])
        # 衔接处：上一句最后一个音 -> 这一句第一个音，映射后音程和原音程差多少
        a_cur, b_prev = phrases[p][0], phrases[p - 1][1]
        I = rp[a_cur] - rp[b_prev - 1]
        q_last = np.array([targets[table[p - 1][j][0][-1]] for j in range(J)])
        q_first = np.array([targets[table[p][j][0][0]] for j in range(J)])
        Mb = q_first[None, :] - q_last[:, None]
        wb = args.w_boundary * (1.0 if gaps[a_cur] < 1.5 else 0.3)
        trans = trans + wb * np.minimum(np.abs(Mb - I), 7)
        tot = acc[:, None] + trans
        back[p] = np.argmin(tot, axis=0)
        acc = tot[back[p], np.arange(J)] + cur
    choice = [0] * P
    choice[-1] = int(np.argmin(acc))
    for p in range(P - 1, 0, -1):
        choice[p - 1] = back[p, choice[p]]

    idx = np.concatenate([table[p][choice[p]][0] for p in range(P)])
    phrase_t = [T[j] for j in choice]
    note_phrase = np.concatenate([[p] * (b - a) for p, (a, b) in enumerate(phrases)])
    hit = float(sum(table[p][choice[p]][2] * dur[a:b].sum()
                    for p, (a, b) in enumerate(phrases)) / dur.sum())
    t = phrase_t[0]

    out_dir = Path(args.notes_json).parent / (args.tag or args.hold)
    out_dir.mkdir(exist_ok=True)
    sr = 22050

    # 原曲片段：用来估节拍（长音重复按键对齐到拍子）和生成对比试听
    y = None
    seg_start = max(0.0, float(on[0]) - 1.0)
    if args.mix:
        y, _ = librosa.load(args.mix, sr=sr, mono=True, offset=seg_start,
                            duration=float(off[-1] - on[0]) + 2)
    grid, beat_len = beat_grid(y, sr, seg_start, args.hold_sub)

    # 松开时间：不晚于下一个音开始前 30ms（同一个键连按时必须先松开）
    release = off.copy()
    for i in range(len(off) - 1):
        nxt = on[i + 1]
        same_key = idx[i] == idx[i + 1]
        if nxt - off[i] < args.legato_gap:
            # 连奏：延到下一个音；同一个键要先松开再按，留 30ms
            release[i] = nxt - (0.03 if same_key else 0.0)
        else:
            release[i] = min(off[i], nxt - 0.03)
        release[i] = max(on[i] + 0.05, release[i])

    mapped = []
    for i, k in enumerate(idx):
        presses = hold_presses(on[i], off[i], grid, beat_len, args.hold, args.hold_min)
        mapped.append({"onset": float(on[i]), "offset": float(off[i]),
                       "orig_midi": int(round(pitch[i])),
                       "phrase": int(note_phrase[i]), "transpose": int(phrase_t[note_phrase[i]]),
                       "target": note_names[k], "key": keys[k], "label": labels[k],
                       "presses": [round(float(x), 3) for x in presses],
                       "release": round(float(release[i]), 3)})
    json.dump({"mode": args.mode, "phrase_transpose": [int(x) for x in phrase_t],
               "tuning_cents": round(tuning * 100, 1), "beat_sec": round(beat_len, 3),
               "hold": args.hold,
               "exact_ratio": round(hit, 3), "targets": note_names, "keys": keys,
               "events": mapped}, open(out_dir / "mapped.json", "w"), ensure_ascii=False, indent=1)

    # 简谱式文本：一行一个乐句，标出该句的移调量；长音后面每多按一次（或每多一拍）加一个 "-"
    def tok(e):
        n_ext = len(e["presses"]) - 1 if args.hold == "repeat" else \
            max(0, int(round((e["offset"] - e["onset"]) / beat_len)) - 1)
        return e["label"] + " -" * n_ext

    lines = []
    for p, (a, b) in enumerate(phrases):
        lines.append(f"[{on[a]:7.2f}s  移调{phrase_t[p]:+3d}] "
                     + " ".join(tok(mapped[i]) for i in range(a, b)))
    (out_dir / "score.txt").write_text(
        f"# 一拍约 {beat_len:.2f}s；'-' 表示延长{'（每个 - 要再按一次同一个键）' if args.hold == 'repeat' else '（每个 - 多按住一拍）'}\n"
        + "\n".join(lines) + "\n")

    # 按键时间轴：每一次按键一行，type=note 是新音，type=hold 是长音的重复按键
    n_press = 0
    with open(out_dir / "keys.csv", "w") as f:
        f.write("press,release,key,label,type\n")
        for e in mapped:
            ps = e["presses"]
            for j, tp in enumerate(ps):
                # repeat：每次按键到下一次按键（或音尾）之间松开；sustain：只有一次按键，按住到 release
                rl = min(ps[j + 1] - 0.03, e["release"]) if j + 1 < len(ps) else e["release"]
                f.write(f"{tp:.3f},{rl:.3f},{e['key']},{e['label']},{'note' if j == 0 else 'hold'}\n")
                n_press += 1

    # 试听：按游戏的拨弦式发声来合成，每次按键响一下
    events = []
    for e, k in zip(mapped, idx):
        ps = e["presses"]
        for j, tp in enumerate(ps):
            end = ps[j + 1] - 0.03 if j + 1 < len(ps) else e["release"]
            events.append((tp, end, targets[k]))
    syn = synth(events, sr, timbre="flute" if args.hold == "sustain" else "pluck")
    sf.write(out_dir / "preview_mapped.wav", syn, sr)
    if y is not None and not args.no_mix_preview:
        a = int(seg_start * sr)
        seg = syn[a:a + len(y)]
        if len(seg) < len(y):
            seg = np.pad(seg, (0, len(y) - len(seg)))
        mix = 0.35 * y + seg
        sf.write(out_dir / "preview_mix.wav", mix / (np.abs(mix).max() + 1e-6), sr)

    n_sw = sum(1 for i in range(1, len(phrase_t)) if phrase_t[i] != phrase_t[i - 1])
    n_long = sum(1 for e in mapped if e["offset"] - e["onset"] >= args.hold_min * beat_len)
    print(f"模式 {args.mode}，音准偏差 {tuning*100:+.0f} 音分，{len(phrases)} 个乐句，换调 {n_sw} 次，"
          f"音级完全对上的时长占比 {hit:.0%}，共 {len(mapped)} 个音")
    print(f"一拍 {beat_len:.2f}s，长音 {n_long} 个，总按键 {n_press} 次（长音处理：{args.hold}）")
    print("\n".join(lines[:12]))
    print(f"-> {out_dir}/mapped.json, score.txt, keys.csv, preview_mapped.wav"
          + (", preview_mix.wav" if args.mix and not args.no_mix_preview else ""))

if __name__ == "__main__":
    main()
