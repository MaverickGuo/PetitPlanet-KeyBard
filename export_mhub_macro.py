"""将 Music2game 生成的 keys.csv 转换为迈从 M HUB（MCHOSE A7 V3 Pro 等）可直接导入的鼠标宏 JSON。

用法:
  python export_mhub_macro.py <keys.csv> --name "伴月同眠_精华" --type 1 -o macros/伴月同眠_精华.json

触发模式 (--type):
  0 = heldDown         按住循环，松开停止
  1 = sameDown         按一下开始循环，再按同一键停止（默认，方便中途打断）
  2 = cycleRepetition  按一下执行
  3 = otherDown        按一下开始循环，按任意其他键停止
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

MAX_EVENTS = 1008   # MCHOSE A7 V3 Pro 板载单宏上限: (4*1024 - 64) / 4
MAX_DELAY_MS = 65535  # uint16 毫秒上限


def append_delay(key_list: list, ms: int):
    while ms > 0:
        chunk = min(ms, MAX_DELAY_MS)
        key_list.append({
            "val": int(chunk),
            "type": "time",
            "press": None,
            "hover": False,
        })
        ms -= chunk


def build_macro_from_notes(
    notes: list,
    name: str,
    macro_type: int = 1,
    min_hold_ms: int = 20,
    same_key_gap_ms: int = 25,
    loop_gap_ms: int = 1500,
) -> dict:
    """从 (press_ms, release_ms, key) 列表构造单个 M HUB 宏对象（时间从 0 起算）。"""
    if not notes:
        raise ValueError("空的音符列表")
    t0 = notes[0][0]
    ns = [[p - t0, rl - t0, k] for p, rl, k in notes]
    for i in range(len(ns) - 1):
        p_cur, r_cur, k_cur = ns[i]
        p_nxt, _, k_nxt = ns[i + 1]
        req_gap = same_key_gap_ms if k_cur == k_nxt else 0
        max_rel = p_nxt - req_gap
        if r_cur > max_rel:
            ns[i][1] = max(p_cur + min_hold_ms, max_rel)

    key_list = []
    for i, (p_cur, r_cur, k_cur) in enumerate(ns):
        hold_ms = max(min_hold_ms, r_cur - p_cur)
        key_list.append({"val": k_cur, "type": "key", "press": "down", "hover": False})
        append_delay(key_list, hold_ms)
        key_list.append({"val": k_cur, "type": "key", "press": "up", "hover": False})
        if i + 1 < len(ns):
            gap_ms = ns[i + 1][0] - (p_cur + hold_ms)
            if gap_ms > 0:
                append_delay(key_list, gap_ms)

    if loop_gap_ms > 0:
        append_delay(key_list, loop_gap_ms)

    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 56:
        raise ValueError(f"宏名称 UTF-8 字节数 ({len(name_bytes)}) 超过板载 56 字节上限，请缩短名称")

    return {
        "name": name,
        "type": int(macro_type),
        "delay": 50,
        "info": {"keyList": key_list},
    }


def load_notes_ms(
    csv_path: Path,
    min_hold_ms: int = 20,
    speed: float = 1.0,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if start_s is not None:
        rows = [r for r in rows if float(r["press"]) >= start_s]
    if end_s is not None:
        rows = [r for r in rows if float(r["press"]) <= end_s]
    if not rows:
        raise ValueError(f"{csv_path} 在指定时间范围内没有按键记录")
    t0 = float(rows[0]["press"])
    notes = []
    for r in rows:
        p = round((float(r["press"]) - t0) * 1000.0 / speed)
        rl = round((float(r["release"]) - t0) * 1000.0 / speed)
        k = r["key"].strip().lower()
        notes.append([p, max(rl, p + min_hold_ms), k])
    return notes


def split_notes_by_limit(
    notes: list,
    max_events: int = MAX_EVENTS,
    min_hold_ms: int = 20,
    same_key_gap_ms: int = 25,
    loop_gap_ms: int = 1500,
) -> list[list]:
    """按自然停顿边界把音符列表切分为若干段，确保每段生成的 keyList <= max_events。"""
    chunks = []
    start = 0
    n = len(notes)
    while start < n:
        # 先二分找从 start 开始最多能装多少个音符（<= max_events）
        lo, hi = start + 1, n
        best = start + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            m = build_macro_from_notes(notes[start:mid], "tmp", 1, min_hold_ms, same_key_gap_ms, loop_gap_ms)
            if len(m["info"]["keyList"]) <= max_events:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best >= n:
            chunks.append(notes[start:n])
            break
        # 在 [best - 35%段长, best] 区间内寻找最长的自然停顿作为切点，避免把乐句拦腰截断
        seg_len = best - start
        search_lo = max(start + 1, best - max(10, int(seg_len * 0.35)))
        split_at = best
        best_gap = -1
        for i in range(search_lo, best):
            gap = notes[i][0] - notes[i - 1][1]
            if gap > best_gap:
                best_gap = gap
                split_at = i
        chunks.append(notes[start:split_at])
        start = split_at
    return chunks


def keys_csv_to_mhub_macro(
    csv_path: Path,
    name: str,
    macro_type: int = 1,
    min_hold_ms: int = 20,
    same_key_gap_ms: int = 25,
    loop_gap_ms: int = 1500,
    speed: float = 1.0,
    start_s: float | None = None,
    end_s: float | None = None,
) -> dict:
    notes = load_notes_ms(csv_path, min_hold_ms=min_hold_ms, speed=speed, start_s=start_s, end_s=end_s)
    return build_macro_from_notes(
        notes, name=name, macro_type=macro_type,
        min_hold_ms=min_hold_ms, same_key_gap_ms=same_key_gap_ms, loop_gap_ms=loop_gap_ms,
    )


def main():
    ap = argparse.ArgumentParser(description="把 keys.csv 转换为 M HUB 可导入的鼠标宏 JSON")
    ap.add_argument("keys_csv", type=Path, help="输入的 keys.csv 路径")
    ap.add_argument("--name", required=True, help="宏名称（UTF-8 <= 56 字节）")
    ap.add_argument("--type", type=int, default=1, choices=[0, 1, 2, 3],
                    help="触发模式: 0=按住循环 1=再按停止(sameDown) 2=单次/循环次数 3=按其他键停止")
    ap.add_argument("--min-hold", type=int, default=20, help="单音最短按住时长(ms)，默认 20")
    ap.add_argument("--same-key-gap", type=int, default=25, help="同键连击最小抬起间隔(ms)，默认 25")
    ap.add_argument("--loop-gap", type=int, default=1500, help="结尾留白时长(ms)，默认 1500")
    ap.add_argument("--speed", type=float, default=1.0, help="播放倍速，默认 1.0")
    ap.add_argument("--start", type=float, default=None, help="截取起始秒数（按 keys.csv 的 press 时间）")
    ap.add_argument("--end", type=float, default=None, help="截取结束秒数（按 keys.csv 的 press 时间）")
    ap.add_argument("--split", action="store_true", help="超过 1008 事件时按自然停顿自动分段导出（并生成 .zip 打包）")
    ap.add_argument("-o", "--out", type=Path, default=None, help="输出 JSON 路径（--split 时为输出目录或前缀）")
    args = ap.parse_args()

    if args.split:
        notes = load_notes_ms(args.keys_csv, min_hold_ms=args.min_hold, speed=args.speed,
                              start_s=args.start, end_s=args.end)
        chunks = split_notes_by_limit(
            notes, max_events=MAX_EVENTS, min_hold_ms=args.min_hold,
            same_key_gap_ms=args.same_key_gap, loop_gap_ms=args.loop_gap,
        )
        out_dir = args.out if (args.out and args.out.suffix == "") else (args.out.parent if args.out else Path("macros"))
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for idx, ch in enumerate(chunks, 1):
            part_name = f"{args.name}_{idx}" if len(chunks) > 1 else args.name
            macro = build_macro_from_notes(
                ch, name=part_name, macro_type=args.type,
                min_hold_ms=args.min_hold, same_key_gap_ms=args.same_key_gap, loop_gap_ms=args.loop_gap,
            )
            p = out_dir / f"{part_name}.json"
            p.write_text(json.dumps(macro, ensure_ascii=False, indent=2), encoding="utf-8")
            n_ev = len(macro["info"]["keyList"])
            dur_s = sum(e["val"] for e in macro["info"]["keyList"] if e["type"] == "time") / 1000
            t_start = ch[0][0] / 1000
            t_end = ch[-1][1] / 1000
            print(f"[done] {p} | 第{idx}/{len(chunks)}段 ({t_start:5.1f}s~{t_end:5.1f}s) | {len(ch)} 音 | 事件 {n_ev}/{MAX_EVENTS} | 时长 {dur_s:.1f}s")
            written.append(p)
        if len(written) > 1:
            zpath = out_dir / f"{args.name}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in written:
                    zf.write(p, arcname=p.name)
            print(f"[zip]  {zpath} （M HUB 可直接一键导入整个压缩包）")
        return

    macro = keys_csv_to_mhub_macro(
        args.keys_csv,
        name=args.name,
        macro_type=args.type,
        min_hold_ms=args.min_hold,
        same_key_gap_ms=args.same_key_gap,
        loop_gap_ms=args.loop_gap,
        speed=args.speed,
        start_s=args.start,
        end_s=args.end,
    )

    n_ev = len(macro["info"]["keyList"])
    total_ms = sum(e["val"] for e in macro["info"]["keyList"] if e["type"] == "time")
    out_path = args.out or (Path("macros") / f"{args.name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(macro, ensure_ascii=False, indent=2), encoding="utf-8")

    status = "OK" if n_ev <= MAX_EVENTS else f"超限! ({n_ev} > {MAX_EVENTS})"
    print(f"[done] {out_path}")
    print(f"  名称: {args.name} | 模式: type={args.type} | 事件数: {n_ev}/{MAX_EVENTS} ({status}) | 总时长: {total_ms/1000:.2f}s")


if __name__ == "__main__":
    main()
