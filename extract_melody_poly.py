"""纯音乐（器乐）的主旋律提取：Basic Pitch 多声部转录 -> 天际线法 + 音区连续性，挑出一条单旋律。

和 extract_melody.py 输出同样格式的 notes.json / melody.mid / f0.npz（f0 由挑出的旋律生成，
供 evaluate.py 当参考；所以对纯音乐，评估的只是"映射"这一步，不含"扒得准不准"）。

用法（在 basicpitch 环境里跑；需要先用 extract_melody.py 分离出 other.wav）:
  python extract_melody_poly.py out/<歌名>/ [--src other|mix]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def skyline(events, hop=0.01, min_amp=0.25, jump_pen=0.15, max_jump=12):
    """events: [(start, end, midi, amp)] 多声部音符。
    逐帧候选 = 该帧正在发声的音；用 Viterbi 选一条路径：
      得分 = 音高（越高越像旋律）* 0.05 + 响度 - 跳进惩罚 * |音程|，超过 max_jump 的跳进额外重罚。
    返回每帧选中的 midi（无则 nan）。"""
    if not events:
        return np.array([])
    T = int(max(e[1] for e in events) / hop) + 1
    active = [[] for _ in range(T)]
    for i, (s, e, p, a) in enumerate(events):
        if a < min_amp:
            continue
        for t in range(int(s / hop), min(T, int(e / hop) + 1)):
            active[t].append((p, a))
    path = np.full(T, np.nan)
    prev_states, prev_scores, backs = None, None, []
    for t in range(T):
        cand = sorted(set(active[t]))
        if not cand:
            backs.append(None)
            if prev_states is not None:
                # 静音：保留上一帧的状态但不输出，让跨静音的连续性仍然生效（衰减）
                backs[-1] = ("gap", prev_states, prev_scores)
            continue
        ps = np.array([c[0] for c in cand], dtype=float)
        am = np.array([c[1] for c in cand], dtype=float)
        emit = 0.05 * ps + am
        if prev_states is None:
            scores = emit
            bp = np.full(len(cand), -1)
        else:
            d = np.abs(ps[None, :] - prev_states[:, None])
            trans = -jump_pen * d - 2.0 * (d > max_jump)
            tot = prev_scores[:, None] + trans
            bp = np.argmax(tot, axis=0)
            scores = tot[bp, np.arange(len(cand))] + emit
        backs.append(("frame", ps, bp))
        prev_states, prev_scores = ps, scores
    # 回溯
    t = T - 1
    while t >= 0 and (backs[t] is None or backs[t][0] == "gap"):
        t -= 1
    if t < 0:
        return path
    k = int(np.argmax(prev_scores))
    while t >= 0:
        b = backs[t]
        if b is None:
            t -= 1
            continue
        if b[0] == "gap":
            t -= 1
            continue
        _, ps, bp = b
        path[t] = ps[k]
        nk = bp[k]
        t -= 1
        # 跳过静音帧，找到上一帧有候选的位置
        while t >= 0 and (backs[t] is None or backs[t][0] == "gap"):
            t -= 1
        if nk < 0:
            break
        k = int(nk)
    return path


def frames_to_notes(path, hop, min_dur=0.08):
    notes = []
    i = 0
    n = len(path)
    while i < n:
        if np.isnan(path[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and path[j + 1] == path[i]:
            j += 1
        dur = (j - i + 1) * hop
        if dur >= min_dur:
            notes.append({"onset": round(i * hop, 3), "offset": round((j + 1) * hop, 3), "pitch": float(path[i])})
        i = j + 1
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song_dir")
    ap.add_argument("--src", default="other", help="other=器乐声部；mix=other+vocals 相加")
    ap.add_argument("--min-amp", type=float, default=0.25)
    args = ap.parse_args()

    import soundfile as sf
    from basic_pitch.inference import predict

    d = Path(args.song_dir)
    if args.src == "mix":
        a, sr = sf.read(d / "other.wav", dtype="float32")
        b, _ = sf.read(d / "vocals.wav", dtype="float32")
        sf.write(d / "_poly_src.wav", a + b, sr)
        src = d / "_poly_src.wav"
    else:
        src = d / f"{args.src}.wav"
    _, _, note_events = predict(str(src), minimum_note_length=80, melodia_trick=True)
    events = [(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in note_events]
    hop = 0.01
    path = skyline(events, hop=hop, min_amp=args.min_amp)
    notes = frames_to_notes(path, hop)

    json.dump(notes, open(d / "notes.json", "w"), ensure_ascii=False, indent=1)
    f0 = np.where(np.isnan(path), 0.0, 440.0 * 2 ** ((np.nan_to_num(path) - 69) / 12))
    conf = (~np.isnan(path)).astype(float)
    db = np.where(np.isnan(path), -80.0, 0.0)
    np.savez(d / "f0.npz", f0=f0, conf=conf, db=db, hop=hop, start=0.0)
    (d / "stem.txt").write_text(f"poly-{args.src}")
    try:
        import pretty_midi
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(73)
        for n in notes:
            inst.notes.append(pretty_midi.Note(90, int(round(n["pitch"])), n["onset"], n["offset"]))
        pm.instruments.append(inst)
        pm.write(str(d / "melody.mid"))
    except Exception:
        pass
    print(f"[poly] {len(events)} 个多声部音符 -> 主旋律 {len(notes)} 个音 -> {d}/notes.json")


if __name__ == "__main__":
    main()
