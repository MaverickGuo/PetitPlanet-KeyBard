"""第一步：从音频里扒出主旋律（单音音符序列）。

流程：Demucs 分离人声 -> torchcrepe 逐帧音高 -> 切分成音符 -> 保存 notes.json / melody.mid

用法:
  python extract_melody.py <音频文件> [--stem vocals|other|none] [--out out/]
  --stem none 表示不分离（纯器乐、本来就是单旋律的音频）。
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import librosa


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate(audio_path, stem, out_dir, device):
    """用 Demucs htdemucs 分离出指定声部，结果缓存到 out_dir/<stem>.wav。"""
    cache = out_dir / f"{stem}.wav"
    if cache.exists():
        y, sr = sf.read(cache, dtype="float32")
        return y.T if y.ndim == 2 else y[None], sr

    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    model = get_model("htdemucs")
    model.eval()
    y, sr = sf.read(audio_path, dtype="float32", always_2d=True)  # (T, C)
    y = y.T
    if sr != model.samplerate:
        y = librosa.resample(y, orig_sr=sr, target_sr=model.samplerate)
        sr = model.samplerate
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    wav = torch.from_numpy(y[:2])
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, split=True,
                              overlap=0.25, progress=True)[0]
    sources = sources * (ref.std() + 1e-8) + ref.mean()
    # 所有声部都缓存，之后换 --stem 不用重新分离
    for i, s in enumerate(model.sources):
        sf.write(out_dir / f"{s}.wav", sources[i].cpu().numpy().T, sr)
    out = sources[model.sources.index(stem)].cpu().numpy()
    return out, sr


def active_ratio(y, sr, start=0.0, duration=None, th_db=-30.0, ref_y=None):
    """声部里"有声音"的时间占比（相对整首最响处 th_db 以内的 0.1s 帧）。"""
    a = int(start * sr)
    b = None if duration is None else a + int(duration * sr)
    m = y.mean(0)[a:b]
    hop = int(0.1 * sr)
    rms = np.sqrt(np.mean(m[: len(m) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    # 以整首混音的平均响度为参照，人声轨里的伴奏渗漏就不会被当成人声
    r = (ref_y if ref_y is not None else y).mean(0)
    ref = np.sqrt(np.mean(r ** 2)) + 1e-9
    return float(np.mean(20 * np.log10(rms / ref + 1e-9) > th_db))


def track_pitch(y, sr, device, hop_s=0.01, fmin=65.0, fmax=1400.0, hp=0.0):
    """torchcrepe 逐帧 f0 + 置信度 + 响度。"""
    import torchcrepe

    mono = y.mean(0) if y.ndim == 2 else y
    mono16 = librosa.resample(mono, orig_sr=sr, target_sr=16000)
    if hp > 0:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, hp, btype="highpass", fs=16000, output="sos")
        mono16 = sosfiltfilt(sos, mono16).astype(np.float32)
    hop = int(16000 * hop_s)
    audio = torch.from_numpy(mono16)[None]
    f0, pd = torchcrepe.predict(audio, 16000, hop, fmin=fmin, fmax=fmax,
                                model="full", batch_size=1024, device=device,
                                return_periodicity=True, decoder=torchcrepe.decode.viterbi)
    f0 = f0[0].cpu().numpy()
    pd = pd[0].cpu().numpy()
    pd = torchcrepe.filter.median(torch.from_numpy(pd)[None], 3)[0].numpy()
    rms = librosa.feature.rms(y=mono16, frame_length=1024, hop_length=hop, center=True)[0]
    n = min(len(f0), len(rms))
    db = librosa.amplitude_to_db(rms[:n], ref=np.max)
    return f0[:n], pd[:n], db, hop_s


def segment_notes(f0, conf, db, hop_s, conf_th=0.5, db_th=-40.0,
                  min_dur=0.08, split_semitone=0.8):
    """把逐帧音高切成音符：有声帧连成段，段内音高跳变超过 split_semitone 就切开。"""
    voiced = (conf > conf_th) & (db > db_th) & (f0 > 0)
    midi = np.where(voiced, librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    # 中值平滑，压掉颤音和毛刺
    sm = midi.copy()
    k = 5
    for i in range(len(midi)):
        w = midi[max(0, i - k // 2): i + k // 2 + 1]
        w = w[~np.isnan(w)]
        sm[i] = np.median(w) if voiced[i] and len(w) else np.nan

    notes = []
    start, buf = None, []

    def flush(end_idx):
        if start is None or not buf:
            return
        dur = (end_idx - start) * hop_s
        if dur >= min_dur:
            notes.append({"onset": round(start * hop_s, 3),
                          "offset": round(end_idx * hop_s, 3),
                          "pitch": float(np.median(buf))})

    for i, p in enumerate(sm):
        if np.isnan(p):
            flush(i)
            start, buf = None, []
            continue
        if start is None:
            start, buf = i, [p]
            continue
        cur = np.median(buf[-10:])
        if abs(p - cur) > split_semitone:
            flush(i)
            start, buf = i, [p]
        else:
            buf.append(p)
    flush(len(sm))

    # 合并：间隔很短且音高相同的相邻音符
    merged = []
    for n in notes:
        if merged and n["onset"] - merged[-1]["offset"] < 0.03 \
                and round(n["pitch"]) == round(merged[-1]["pitch"]):
            merged[-1]["offset"] = n["offset"]
        else:
            merged.append(n)
    return merged


def write_midi(notes, path, key="pitch"):
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tempo = 500000  # 120 bpm -> 1 beat = 0.5 s
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo))
    events = []
    for n in notes:
        p = int(round(n[key]))
        events.append((n["onset"], "note_on", p))
        events.append((n["offset"], "note_off", p))
    events.sort(key=lambda e: (e[0], e[1] == "note_on"))
    t_prev = 0.0
    for t, typ, p in events:
        ticks = int(round((t - t_prev) / 0.5 * 480))
        tr.append(mido.Message(typ, note=p, velocity=90 if typ == "note_on" else 0, time=max(0, ticks)))
        t_prev = t
    mid.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--stem", default="auto", choices=["auto", "vocals", "other", "bass", "none"],
                    help="auto：人声轨有内容的时间够多就扒人声，否则扒器乐(other)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--start", type=float, default=0.0, help="只处理从这里开始的片段（秒）")
    ap.add_argument("--duration", type=float, default=None, help="片段长度（秒）")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--fmin", type=float, default=65.0, help="音高追踪下限 Hz（纯音乐可设 250~330 过滤低音伴奏）")
    ap.add_argument("--fmax", type=float, default=1400.0, help="音高追踪上限 Hz（纯音乐可设 1050~1200 过滤泛音）")
    ap.add_argument("--hp", type=float, default=0.0, help="追踪前高通滤波截止频率 Hz（如 250）")
    args = ap.parse_args()

    device = pick_device()
    name = Path(args.audio).stem
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[device] {device}")

    if args.stem == "none":
        y, sr = sf.read(args.audio, dtype="float32", always_2d=True)
        y = y.T
    else:
        stem = args.stem
        if stem == "auto":
            y, sr = separate(args.audio, "vocals", out_dir, device)
            mix = sum(sf.read(out_dir / f"{s}.wav", dtype="float32")[0].T
                      for s in ["vocals", "drums", "bass", "other"])
            ratio = active_ratio(y, sr, args.start, args.duration, ref_y=mix)
            stem = "vocals" if ratio >= 0.25 else "other"
            print(f"[auto] 人声有效时长占比 {ratio:.0%} -> 用 {stem}")
            if stem != "vocals":
                y, sr = separate(args.audio, stem, out_dir, device)
        else:
            y, sr = separate(args.audio, stem, out_dir, device)
        (out_dir / "stem.txt").write_text(stem)

    if args.start or args.duration:
        a = int(args.start * sr)
        b = None if args.duration is None else a + int(args.duration * sr)
        y = y[:, a:b]

    # torchcrepe 在 MPS 上有算子不支持时退回 CPU
    try:
        f0, conf, db, hop_s = track_pitch(y, sr, device, fmin=args.fmin, fmax=args.fmax, hp=args.hp)
    except Exception as e:
        print(f"[crepe] {device} 失败（{e.__class__.__name__}），改用 cpu")
        f0, conf, db, hop_s = track_pitch(y, sr, "cpu", fmin=args.fmin, fmax=args.fmax, hp=args.hp)

    notes = segment_notes(f0, conf, db, hop_s, conf_th=args.conf)
    for n in notes:
        n["onset"] += args.start
        n["offset"] += args.start
    np.savez(out_dir / "f0.npz", f0=f0, conf=conf, db=db, hop=hop_s, start=args.start)
    with open(out_dir / "notes.json", "w") as f:
        json.dump(notes, f, ensure_ascii=False, indent=1)
    write_midi(notes, out_dir / "melody.mid")
    print(f"[done] {len(notes)} 个音符 -> {out_dir}/notes.json, melody.mid")


if __name__ == "__main__":
    main()
