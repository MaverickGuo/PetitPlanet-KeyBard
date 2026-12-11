"""与提取方法无关的旋律可信度：挑出来的音在原声部频谱里是不是"突出"的那个。

对每个有音符的帧，取 CQT（半音分辨率）里该音高（含上下 1 个八度的谐波合并）的能量，除以该帧最大能量。
主旋律音通常是最突出的，所以这个比值越接近 1 越可信。也输出"该音是该帧前 3 强音级之一"的比例。

用法: python salience.py <声部 wav> <notes.json> [更多 notes.json ...]
"""
import json
import sys

import numpy as np
import librosa


def main():
    wav = sys.argv[1]
    y, sr = librosa.load(wav, sr=22050, mono=True)
    hop = 512
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C2"),
                           n_bins=72, bins_per_octave=12))
    C = librosa.amplitude_to_db(C, ref=np.max)
    C = np.maximum(C + 60, 0)  # 0..60 dB 以上
    chroma = np.zeros((12, C.shape[1]))
    for b in range(72):
        chroma[(b + 0) % 12] += C[b]          # C2 起，bin b 的音级 = b % 12
    t_frames = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)
    for nj in sys.argv[2:]:
        notes = json.load(open(nj))
        ratio, top3, n = [], 0, 0
        for x in notes:
            a, b = np.searchsorted(t_frames, [x["onset"], x["offset"]])
            if b <= a:
                continue
            pc = int(round(x["pitch"])) % 12
            seg = chroma[:, a:b].mean(1)
            if seg.max() <= 0:
                continue
            ratio.append(seg[pc] / seg.max())
            top3 += pc in np.argsort(seg)[-3:]
            n += 1
        dur = sum(x["offset"] - x["onset"] for x in notes)
        print(f"salience {np.mean(ratio):.2f}  top3 {top3 / max(n, 1):.0%}  notes {len(notes)}  melody_sec {dur:.0f}  {nj}")


if __name__ == "__main__":
    main()
