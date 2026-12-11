"""批量：对 out/ 下每首已提取的歌，小网格调参 -> 用最优参数出最终版 -> 汇总"适不适合游戏"的指标。

用法:
  python batch_map.py [--hold sustain] [--music music]
输出:
  out/<歌名>/best/        最优参数的映射结果（score.txt / keys.csv / preview_mapped.wav ...）
  report/summary.csv      每首歌一行
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from evaluate import evaluate

GRID = {
    "--switch-cost": [1, 3, 6],
    "--w-boundary": [1, 2, 4],
    "--legato-gap": [0.35, 0.5],
    "--merge-short": [0, 0.15],
}


def run_map(notes_json, hold, tag, params, mix=None):
    cmd = [sys.executable, "map_to_keys.py", str(notes_json), "--hold", hold, "--tag", tag]
    for k, v in params.items():
        cmd += [k, str(v)]
    if mix:
        cmd += ["--mix", str(mix), "--no-mix-preview"]
    subprocess.run(cmd, check=True, capture_output=True)
    return Path(notes_json).parent / tag / "mapped.json"


def song_features(song_dir, mapped):
    """和"适不适合在七键游戏里弹"有关的特征。"""
    notes = json.load(open(song_dir / "notes.json"))
    m = json.load(open(mapped))
    on = np.array([n["onset"] for n in notes])
    off = np.array([n["offset"] for n in notes])
    p = np.round([n["pitch"] for n in notes])
    span = (off[-1] - on[0]) if len(on) else 1.0
    ev = m["events"]
    # 每句的音域（半音），超过 11 就必须折八度
    by_phrase = {}
    for e in ev:
        by_phrase.setdefault(e["phrase"], []).append(e["orig_midi"])
    wide = np.mean([max(v) - min(v) > 11 for v in by_phrase.values()])
    # 最密的 5 秒窗口里的音符速率（太快手按不过来）
    peak = 0.0
    for t in on:
        peak = max(peak, np.sum((on >= t) & (on < t + 5)) / 5)
    stem = (song_dir / "stem.txt").read_text().strip() if (song_dir / "stem.txt").exists() else "?"
    return {
        "stem": stem,
        "n_notes": len(notes),
        "melody_sec": float(np.sum(off - on)),
        "notes_per_sec": len(notes) / span,
        "peak_notes_per_sec": peak,
        "range_semitones": float(p.max() - p.min()) if len(p) else 0.0,
        "wide_phrase_frac": float(wide),
        "exact_ratio": m["exact_ratio"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", default="sustain")
    ap.add_argument("--music", default="music")
    ap.add_argument("--only", default=None, help="只处理歌名包含这个字符串的")
    args = ap.parse_args()

    songs = sorted(d for d in Path("out").iterdir() if (d / "notes.json").exists() and (d / "f0.npz").exists())
    if args.only:
        songs = [d for d in songs if args.only in d.name]
    rows = []
    keys = list(GRID)
    for d in songs:
        best = None
        for vals in itertools.product(*GRID.values()):
            params = dict(zip(keys, vals))
            r = evaluate(run_map(d / "notes.json", args.hold, "_tune", params))
            if best is None or r["score"] > best[0]["score"]:
                best = (r, params)
        default = evaluate(run_map(d / "notes.json", args.hold, "_tune", {}))
        mix = Path(args.music) / f"{d.name}.flac"
        mapped = run_map(d / "notes.json", args.hold, "best", best[1], mix if mix.exists() else None)
        r = evaluate(mapped)
        (d / "best" / "params.json").write_text(json.dumps(best[1], indent=1))
        f = song_features(d, mapped)
        row = {"song": d.name, "score": round(r["score"], 1), "default_score": round(default["score"], 1)}
        row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()})
        row.update({k: round(r[k], 3) for k in ["voicing_recall", "gaps_per_min", "frag_frac", "onset_recall",
                                                 "chroma_acc", "interval_match", "boundary_err", "extra_leaps_pm"]})
        row["n_switch"] = r["n_switch"]
        row.update({k.lstrip("-"): v for k, v in best[1].items()})
        rows.append(row)
        print(f"{row['score']:5.1f} (默认 {row['default_score']:5.1f})  {f['stem']:6s}  "
              f"{f['notes_per_sec']:.1f}音/s 峰值{f['peak_notes_per_sec']:.1f}  {d.name}", flush=True)
        tune_dir = d / "_tune"
        for x in tune_dir.glob("*"):
            x.unlink()
        tune_dir.rmdir()

    Path("report").mkdir(exist_ok=True)
    with open("report/summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("-> report/summary.csv")


if __name__ == "__main__":
    main()
