#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple


def parse_stat_file(pid: int) -> Optional[Tuple[int, int, int, int]]:
    """Return (ppid, utime, stime, rss_pages) for a process, or None if unavailable."""
    stat_path = f"/proc/{pid}/stat"
    statm_path = f"/proc/{pid}/statm"
    try:
        with open(stat_path, "r", encoding="utf-8") as f:
            stat_line = f.read().strip()
    except OSError:
        return None

    try:
        with open(statm_path, "r", encoding="utf-8") as f:
            statm_line = f.read().strip()
    except OSError:
        return None

    right_paren = stat_line.rfind(")")
    if right_paren == -1:
        return None
    tail = stat_line[right_paren + 2 :].split()
    if len(tail) < 22:
        return None

    try:
        ppid = int(tail[1])
        utime = int(tail[11])
        stime = int(tail[12])
        rss_pages = int(statm_line.split()[1])
    except (ValueError, IndexError):
        return None

    return ppid, utime, stime, rss_pages


def get_process_tree_pids(root_pid: int) -> Set[int]:
    """Return all descendant PIDs (including root) using /proc parent links."""
    proc_pids: List[int] = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            proc_pids.append(int(name))

    ppid_to_children: Dict[int, List[int]] = {}
    for pid in proc_pids:
        stat = parse_stat_file(pid)
        if stat is None:
            continue
        ppid = stat[0]
        ppid_to_children.setdefault(ppid, []).append(pid)

    seen: Set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(ppid_to_children.get(pid, []))

    return seen


def sample_cpu_and_rss(pids: Iterable[int], page_size: int, clk_tck: int) -> Tuple[float, float]:
    """Return (cpu_time_sec_sum, rss_mb_sum) for currently alive PIDs."""
    cpu_ticks = 0
    rss_pages = 0
    for pid in pids:
        stat = parse_stat_file(pid)
        if stat is None:
            continue
        _, utime, stime, rss = stat
        cpu_ticks += utime + stime
        rss_pages += rss

    cpu_time_sec = cpu_ticks / float(clk_tck)
    rss_mb = (rss_pages * page_size) / (1024.0 * 1024.0)
    return cpu_time_sec, rss_mb


def parse_csv_lines(raw: str, expected_cols: int) -> List[List[str]]:
    rows: List[List[str]] = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < expected_cols:
            continue
        rows.append(cols)
    return rows


def sample_gpu_metrics(target_pids: Set[int]) -> Tuple[Optional[float], Optional[float], str]:
    """
    Return (sum_gpu_mem_mb, max_gpu_util_percent, active_gpu_uuids_csv).
    If NVIDIA tooling is unavailable or no matching GPU processes are found, returns Nones/empty.
    """
    if not target_pids:
        return None, None, ""

    try:
        proc_query = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        return None, None, ""

    proc_rows = parse_csv_lines(proc_query, 3)
    gpu_mem_by_uuid: Dict[str, float] = {}
    for pid_s, gpu_uuid, used_mem_s in proc_rows:
        try:
            pid = int(pid_s)
            used_mem = float(used_mem_s)
        except ValueError:
            continue
        if pid not in target_pids:
            continue
        gpu_mem_by_uuid[gpu_uuid] = gpu_mem_by_uuid.get(gpu_uuid, 0.0) + used_mem

    if not gpu_mem_by_uuid:
        return None, None, ""

    active_uuids = sorted(gpu_mem_by_uuid.keys())
    sum_gpu_mem_mb = sum(gpu_mem_by_uuid.values())

    try:
        gpu_query = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=gpu_uuid,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        gpu_rows = parse_csv_lines(gpu_query, 2)
        util_by_uuid = {}
        for uuid, util_s in gpu_rows:
            try:
                util_by_uuid[uuid] = float(util_s)
            except ValueError:
                continue
        active_utils = [util_by_uuid[u] for u in active_uuids if u in util_by_uuid]
        max_gpu_util = max(active_utils) if active_utils else None
    except (subprocess.SubprocessError, FileNotFoundError):
        max_gpu_util = None

    return sum_gpu_mem_mb, max_gpu_util, ";".join(active_uuids)


def ensure_csv_header(path: str, fieldnames: List[str]) -> None:
    exists = os.path.exists(path)
    needs_header = (not exists) or os.path.getsize(path) == 0
    if needs_header:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a command and record runtime + CPU/GPU usage.")
    parser.add_argument("--label", required=True, help="Method label written to CSV")
    parser.add_argument("--backbone", default="", help="Backbone identifier")
    parser.add_argument("--id-dataset", default="", help="ID dataset")
    parser.add_argument("--ood-dataset", default="", help="OOD dataset")
    parser.add_argument("--ood-split", default="", help="OOD split")
    parser.add_argument("--output-csv", required=True, help="Path to append measurements")
    parser.add_argument("--sample-interval", type=float, default=0.5, help="Sampling interval in seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute after --")
    args = parser.parse_args()

    if not args.command:
        print("No command provided. Use -- <command> ...", file=sys.stderr)
        return 2

    command = args.command
    if command and command[0] == "--":
        command = command[1:]

    if not command:
        print("No command provided after --", file=sys.stderr)
        return 2

    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    page_size = os.sysconf("SC_PAGE_SIZE")

    print("[measure] Running command:", " ".join(command), flush=True)
    started_at = dt.datetime.now(dt.timezone.utc)
    wall_start = time.perf_counter()

    proc = subprocess.Popen(command)

    peak_cpu_percent = 0.0
    peak_rss_mb = 0.0
    peak_gpu_mem_mb = 0.0
    peak_gpu_util_percent = 0.0

    cpu_percent_samples: List[float] = []
    gpu_util_samples: List[float] = []

    prev_wall = time.perf_counter()
    initial_pids = get_process_tree_pids(proc.pid)
    prev_cpu_time_sec, rss_mb = sample_cpu_and_rss(initial_pids, page_size, clk_tck)
    peak_rss_mb = max(peak_rss_mb, rss_mb)

    while proc.poll() is None:
        time.sleep(max(args.sample_interval, 0.1))
        now_wall = time.perf_counter()

        tree_pids = get_process_tree_pids(proc.pid)
        curr_cpu_time_sec, curr_rss_mb = sample_cpu_and_rss(tree_pids, page_size, clk_tck)

        dt_wall = max(now_wall - prev_wall, 1e-6)
        cpu_percent = max(0.0, (curr_cpu_time_sec - prev_cpu_time_sec) / dt_wall * 100.0)

        cpu_percent_samples.append(cpu_percent)
        peak_cpu_percent = max(peak_cpu_percent, cpu_percent)
        peak_rss_mb = max(peak_rss_mb, curr_rss_mb)

        gpu_mem_mb, gpu_util, _ = sample_gpu_metrics(tree_pids)
        if gpu_mem_mb is not None:
            peak_gpu_mem_mb = max(peak_gpu_mem_mb, gpu_mem_mb)
        if gpu_util is not None:
            gpu_util_samples.append(gpu_util)
            peak_gpu_util_percent = max(peak_gpu_util_percent, gpu_util)

        prev_wall = now_wall
        prev_cpu_time_sec = curr_cpu_time_sec

    exit_code = proc.wait()
    wall_end = time.perf_counter()
    ended_at = dt.datetime.now(dt.timezone.utc)

    final_pids = get_process_tree_pids(proc.pid)
    _, final_rss_mb = sample_cpu_and_rss(final_pids, page_size, clk_tck)
    peak_rss_mb = max(peak_rss_mb, final_rss_mb)
    final_gpu_mem_mb, final_gpu_util, gpu_uuids = sample_gpu_metrics(final_pids)
    if final_gpu_mem_mb is not None:
        peak_gpu_mem_mb = max(peak_gpu_mem_mb, final_gpu_mem_mb)
    if final_gpu_util is not None:
        gpu_util_samples.append(final_gpu_util)
        peak_gpu_util_percent = max(peak_gpu_util_percent, final_gpu_util)

    wall_time_sec = max(0.0, wall_end - wall_start)
    avg_cpu_percent = sum(cpu_percent_samples) / len(cpu_percent_samples) if cpu_percent_samples else 0.0
    avg_gpu_util_percent = sum(gpu_util_samples) / len(gpu_util_samples) if gpu_util_samples else 0.0

    row = {
        "timestamp_utc": started_at.isoformat(),
        "label": args.label,
        "backbone": args.backbone,
        "id_dataset": args.id_dataset,
        "ood_split": args.ood_split,
        "ood_dataset": args.ood_dataset,
        "command": " ".join(command),
        "exit_code": exit_code,
        "wall_time_sec": f"{wall_time_sec:.6f}",
        "avg_cpu_percent": f"{avg_cpu_percent:.3f}",
        "peak_cpu_percent": f"{peak_cpu_percent:.3f}",
        "peak_rss_mb": f"{peak_rss_mb:.3f}",
        "avg_gpu_util_percent": f"{avg_gpu_util_percent:.3f}" if gpu_util_samples else "",
        "peak_gpu_util_percent": f"{peak_gpu_util_percent:.3f}" if gpu_util_samples else "",
        "peak_gpu_mem_mb": f"{peak_gpu_mem_mb:.3f}" if peak_gpu_mem_mb > 0 else "",
        "gpu_uuids": gpu_uuids,
        "sample_interval_sec": f"{max(args.sample_interval, 0.1):.3f}",
        "finished_at_utc": ended_at.isoformat(),
    }

    fieldnames = [
        "timestamp_utc",
        "label",
        "backbone",
        "id_dataset",
        "ood_split",
        "ood_dataset",
        "command",
        "exit_code",
        "wall_time_sec",
        "avg_cpu_percent",
        "peak_cpu_percent",
        "peak_rss_mb",
        "avg_gpu_util_percent",
        "peak_gpu_util_percent",
        "peak_gpu_mem_mb",
        "gpu_uuids",
        "sample_interval_sec",
        "finished_at_utc",
    ]

    ensure_csv_header(args.output_csv, fieldnames)
    with open(args.output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)

    print(f"[measure] Exit code: {exit_code}")
    print(f"[measure] Wall time (s): {wall_time_sec:.3f}")
    print(f"[measure] Peak CPU %: {peak_cpu_percent:.2f}")
    print(f"[measure] Peak RSS (MB): {peak_rss_mb:.2f}")
    if peak_gpu_mem_mb > 0:
        print(f"[measure] Peak GPU mem (MB): {peak_gpu_mem_mb:.2f}")
    if gpu_util_samples:
        print(f"[measure] Peak GPU util %: {peak_gpu_util_percent:.2f}")
    print(f"[measure] Appended to: {args.output_csv}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())