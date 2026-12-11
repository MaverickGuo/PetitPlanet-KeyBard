"""用 evaluate.py 的总分自动调 map_to_keys.py 的参数（网格搜索）。

用法:
  python tune.py out/<歌名>/notes.json [--hold sustain] [--top 8]
每组参数跑一次映射（输出到 <歌名>/_tune/，反复覆盖），按总分排序打印前几名。
"""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

from evaluate import evaluate

GRID = {
    "--switch-cost": [0, 1, 3, 6],
    "--w-boundary": [0, 1, 2, 4],
    "--merge-short": [0, 0.1, 0.15, 0.22],
    "--legato-gap": [0.2, 0.35, 0.5],
    "--phrase-gap": [0.3, 0.5, 0.8],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes_json")
    ap.add_argument("--hold", default="sustain")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    keys = list(GRID)
    results = []
    combos = list(itertools.product(*GRID.values()))
    for i, vals in enumerate(combos):
        cmd = [sys.executable, "map_to_keys.py", args.notes_json, "--hold", args.hold, "--tag", "_tune"]
        for k, v in zip(keys, vals):
            cmd += [k, str(v)]
        subprocess.run(cmd, check=True, capture_output=True)
        r = evaluate(Path(args.notes_json).parent / "_tune" / "mapped.json")
        results.append((r["score"], vals, r))
        print(f"\r{i + 1}/{len(combos)}", end="", flush=True)
    print()
    results.sort(key=lambda x: -x[0])
    short = [k.lstrip("-") for k in keys]
    print(f"{'score':>6} " + " ".join(f"{k:>12}" for k in short)
          + "   recall  gaps/min   frag  melisma  chroma  interval  bnd_err  switch")
    for s, vals, r in results[: args.top]:
        print(f"{s:6.1f} " + " ".join(f"{v:>12}" for v in vals)
              + f"   {r['voicing_recall']:5.0%}  {r['gaps_per_min']:8.1f}  {r['frag_frac']:5.0%}  {r['onset_recall']:7.0%}"
                f"  {r['chroma_acc']:6.0%}  {r['interval_match']:8.0%}  {r['boundary_err']:7.2f}  {r['n_switch']:6d}")


if __name__ == "__main__":
    main()
