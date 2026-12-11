"""将标准 MIDI 文件（尤其是双轨钢琴谱）提取为单音主旋律 notes.json + f0.npz，
直接接入 Music2game 的 map_to_keys.py / evaluate.py / highlight.py / export_mhub_macro.py。

做法：
  1. 完整解析 MIDI 速度变化（set_tempo），得到精确的秒级 (onset, offset, pitch, velocity)。
  2. 默认自动选择平均音高最高的主旋律轨（钢琴右手轨），也可用 --track 指定轨道号。
  3. 顶部天际线法（Top-note skyline）：
     - 同一时间窗口（默认 35ms）内同时按下的和弦，只保留最高音（主旋律声部）；
     - 若前一个长音在后一个更高或新起音之后才松开，则在后音起音处截断为单音序列（适配笛子单音）。
  4. 生成 notes.json、melody.mid、f0.npz（供 evaluate.py 和 highlight.py 副歌检测使用）。

用法:
  python midi_to_notes.py "path/to/song.mid" [--track 1] [--out out_midi]
"""
import argparse
import json
from pathlib import Path

import librosa
import mido
import numpy as np


def build_tempo_map(mid: mido.MidiFile):
    """收集全曲所有 tempo 事件，返回按 tick 排序的 [(tick, tempo_us)]。"""
    tempos = [(0, 500000)]
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                tempos.append((t, msg.tempo))
    tempos.sort(key=lambda x: x[0])
    # 同一 tick 保留最后一条
    dedup = []
    for tick, tempo in tempos:
        if dedup and dedup[-1][0] == tick:
            dedup[-1] = (tick, tempo)
        else:
            dedup.append((tick, tempo))
    return dedup


def tick_to_sec(tick: int, tempos: list, tpb: int) -> float:
    sec = 0.0
    prev_tick, prev_tempo = 0, tempos[0][1]
    for t_tick, t_tempo in tempos[1:]:
        if tick <= t_tick:
            break
        sec += (t_tick - prev_tick) * prev_tempo / (tpb * 1_000_000.0)
        prev_tick, prev_tempo = t_tick, t_tempo
    sec += (tick - prev_tick) * prev_tempo / (tpb * 1_000_000.0)
    return sec


def extract_track_notes(mid: mido.MidiFile, track_idx: int):
    tempos = build_tempo_map(mid)
    tpb = mid.ticks_per_beat
    tr = mid.tracks[track_idx]
    tick = 0
    active = {}  # (channel, note) -> [(onset_tick, vel)]
    raw_notes = []
    for msg in tr:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if active.get(key):
                on_tick, vel = active[key].pop(0)
                on_s = tick_to_sec(on_tick, tempos, tpb)
                off_s = tick_to_sec(tick, tempos, tpb)
                if off_s > on_s + 0.01:
                    raw_notes.append({
                        "onset": on_s,
                        "offset": off_s,
                        "pitch": float(msg.note),
                        "vel": int(vel),
                    })
    raw_notes.sort(key=lambda n: (n["onset"], -n["pitch"]))
    return raw_notes


def pick_melody_track(mid: mido.MidiFile) -> int:
    best_idx, best_score = None, -1e9
    for idx, tr in enumerate(mid.tracks):
        pitches = [m.note for m in tr if m.type == "note_on" and m.velocity > 0]
        if len(pitches) < 10:
            continue
        med = float(np.median(pitches))
        # 优先选音高更高（右手/主旋律）且音符数量充足的轨
        score = med + 2.0 * np.log1p(len(pitches))
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx is None:
        raise ValueError("MIDI 中未找到包含音符的轨道")
    return best_idx


def skyline_monophonic(raw_notes: list, chord_win: float = 0.035, min_dur: float = 0.04) -> list:
    """和弦取最高音 + 单音化截断。"""
    if not raw_notes:
        return []
    # 1. 将 chord_win 秒内的同时起音归为一组，每组只取最高音
    groups = []
    cur = [raw_notes[0]]
    for n in raw_notes[1:]:
        if n["onset"] - cur[0]["onset"] <= chord_win:
            cur.append(n)
        else:
            groups.append(cur)
            cur = [n]
    groups.append(cur)

    top = [max(g, key=lambda x: (x["pitch"], x["vel"])) for g in groups]

    # 2. 若某音完全被前一个更高的长音盖住（伴奏填充音），过滤掉
    filtered = []
    for n in top:
        if filtered:
            prev = filtered[-1]
            # 如果当前音比前一个还在持续的音低超过 5 半音且起音远早于前音结束，多半是伴奏内声部
            if n["onset"] < prev["offset"] - 0.05 and n["pitch"] < prev["pitch"] - 5:
                continue
        filtered.append(dict(n))

    # 3. 单音截断（前音在后音起音处结束）
    mono = []
    for i, n in enumerate(filtered):
        on = n["onset"]
        off = n["offset"]
        if i + 1 < len(filtered):
            off = min(off, filtered[i + 1]["onset"])
        if off - on >= min_dur:
            mono.append({
                "onset": round(on, 3),
                "offset": round(off, 3),
                "pitch": float(n["pitch"]),
            })
    return mono


def synthesize_f0(notes: list, hop: float = 0.01):
    """由单音序列生成 f0.npz，供 evaluate.py / highlight.py 使用。"""
    if not notes:
        return np.zeros(1), np.zeros(1), np.full(1, -80.0), hop
    end_t = max(n["offset"] for n in notes) + 0.5
    n_fr = int(np.ceil(end_t / hop))
    f0 = np.zeros(n_fr, dtype=np.float32)
    conf = np.zeros(n_fr, dtype=np.float32)
    db = np.full(n_fr, -80.0, dtype=np.float32)
    for n in notes:
        a = max(0, int(round(n["onset"] / hop)))
        b = min(n_fr, int(round(n["offset"] / hop)))
        if b > a:
            f0[a:b] = float(librosa.midi_to_hz(n["pitch"]))
            conf[a:b] = 1.0
            db[a:b] = -10.0
    return f0, conf, db, hop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi", type=Path)
    ap.add_argument("--track", type=int, default=None, help="指定轨道号（默认自动选最高音轨）")
    ap.add_argument("--out", type=Path, default=Path("out_midi"))
    ap.add_argument("--chord-win", type=float, default=0.035, help="同时和弦判定窗口（秒）")
    args = ap.parse_args()

    mid = mido.MidiFile(str(args.midi))
    tr_idx = args.track if args.track is not None else pick_melody_track(mid)
    raw = extract_track_notes(mid, tr_idx)
    notes = skyline_monophonic(raw, chord_win=args.chord_win)

    out_dir = args.out / args.midi.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "notes.json", "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=1)
    f0, conf, db, hop = synthesize_f0(notes)
    np.savez(out_dir / "f0.npz", f0=f0, conf=conf, db=db, hop=hop, start=0.0)
    (out_dir / "stem.txt").write_text(f"midi-t{tr_idx}", encoding="utf-8")

    p = np.array([n["pitch"] for n in notes])
    print(f"[done] {args.midi.name} (Track {tr_idx}: raw={len(raw)} -> mono={len(notes)} 音, "
          f"音域={p.min():.0f}..{p.max():.0f} ({p.max()-p.min():.0f}st)) -> {out_dir}")


if __name__ == "__main__":
    main()
