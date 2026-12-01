"""Parse ``ncu --csv --page raw`` exports and print side-by-side Markdown tables."""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys

METRICS_SPEC = [
    ("Duration (us)", ["gpu__time_duration.sum"], "time_us"),
    ("DRAM BW (% Peak)", ["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"], "pct"),
    ("SM Compute (% Peak)", ["sm__throughput.avg.pct_of_peak_sustained_elapsed"], "pct"),
    ("L2 Cache (% Peak)", ["lts__throughput.avg.pct_of_peak_sustained_elapsed"], "pct"),
    ("Tensor Pipe Active (%)", ["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"], "pct"),
    ("DRAM Read (MB)", ["dram__bytes_read.sum"], "bytes_mb"),
    ("DRAM Write (MB)", ["dram__bytes_write.sum"], "bytes_mb"),
    ("L2 Hit Rate (%)", ["lts__t_sector_hit_rate.pct"], "pct"),
    ("Achieved Occupancy (%)", ["sm__warps_active.avg.pct_of_peak_sustained_active"], "pct"),
    ("Grid Size", ["launch__grid_size"], "int"),
    ("Block Size", ["launch__block_size"], "int"),
    ("Registers / Thread", ["launch__registers_per_thread"], "int"),
    ("Static SMEM (KB)", ["launch__shared_mem_per_block_static"], "bytes_kb"),
    ("Dynamic SMEM (KB)", ["launch__shared_mem_per_block_dynamic"], "bytes_kb"),
    ("Stall: Long Scoreboard (%)", ["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"], "pct"),
    ("Stall: Short Scoreboard (%)", ["smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"], "pct"),
    ("Stall: Barrier (%)", ["smsp__warp_issue_stalled_barrier_per_warp_active.pct"], "pct"),
    ("Stall: Math Throttle (%)", ["smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"], "pct"),
    ("Stall: LG Throttle (%)", ["smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"], "pct"),
    ("Stall: Wait (%)", ["smsp__warp_issue_stalled_wait_per_warp_active.pct"], "pct"),
]


def _to_float(val: str) -> float | None:
    if val is None:
        return None
    s = val.strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _convert_unit(val: float, unit: str, fmt: str) -> str:
    u = (unit or "").strip().lower()
    if fmt == "time_us":
        if u in ("ns", "nsecond"):
            val /= 1e3
        elif u in ("ms", "msecond"):
            val *= 1e3
        elif u in ("s", "second"):
            val *= 1e6
        return f"{val:.2f}"
    if fmt == "bytes_mb":
        if u in ("byte", "bytes", "b", ""):
            val /= 1024 * 1024
        elif u in ("kbyte", "kb"):
            val /= 1024
        elif u in ("gbyte", "gb"):
            val *= 1024
        return f"{val:.2f}"
    if fmt == "bytes_kb":
        if u in ("byte", "bytes", "b", ""):
            val /= 1024
        elif u in ("mbyte", "mb"):
            val *= 1024
        return f"{val:.1f}"
    if fmt == "pct":
        return f"{val:.1f}%"
    if fmt == "int":
        return f"{int(round(val))}"
    return f"{val:.2f}"


def parse_ncu_raw_csv(csv_path: str) -> list[dict]:
    """Parse an ``ncu --csv --page raw`` export, skipping leading logs and unit rows."""
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    header_idx = None
    for idx, line in enumerate(lines):
        if line.startswith('"ID"') or line.startswith("ID,"):
            header_idx = idx
            break
    if header_idx is None:
        raise RuntimeError(f"NCU CSV header ('ID', ...) not found in {csv_path}")

    reader = csv.reader(io.StringIO("".join(lines[header_idx:])))
    headers = next(reader)
    units_row = next(reader, None)

    units: dict[str, str] = {}
    data_rows: list[list[str]] = []
    if units_row is not None:
        if units_row and units_row[0].strip() == "":
            units = {h: u for h, u in zip(headers, units_row)}
        else:
            data_rows.append(units_row)
    for row in reader:
        if row and row[0].strip().isdigit():
            data_rows.append(row)

    return [{"row": {h: v for h, v in zip(headers, row)}, "units": units} for row in data_rows]


def extract_metric(entry: dict, candidates: list[str], fmt: str) -> str:
    row = entry["row"]
    units = entry["units"]
    for key in candidates:
        if key in row:
            v = _to_float(row[key])
            if v is not None:
                return _convert_unit(v, units.get(key, ""), fmt)
    return "-"


def print_markdown_table(title: str, col_labels: list[str], entries: list[dict]) -> None:
    print(f"\n### {title}\n")
    header = "| Metric | " + " | ".join(col_labels) + " |"
    sep = "|---|" + "|".join(["---:" for _ in col_labels]) + "|"
    print(header)
    print(sep)

    knames = []
    for entry in entries:
        raw_name = entry["row"].get("Kernel Name", "-")
        short_name = raw_name.split("(")[0].split("<")[0]
        if len(short_name) > 28:
            short_name = short_name[:25] + "..."
        knames.append(f"`{short_name}`")
    print("| Kernel | " + " | ".join(knames) + " |")

    for display_name, candidates, fmt in METRICS_SPEC:
        vals = [extract_metric(e, candidates, fmt) for e in entries]
        print(f"| {display_name} | " + " | ".join(vals) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse NCU raw CSV and print Markdown summary")
    parser.add_argument("csv_path", type=str)
    parser.add_argument("--T", type=int, default=None)
    parser.add_argument("--ours-only", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        print(f"File not found: {args.csv_path}", file=sys.stderr)
        sys.exit(1)

    kernels = parse_ncu_raw_csv(args.csv_path)
    t_tag = f" (T={args.T})" if args.T is not None else ""
    print(f"Parsed {args.csv_path}: {len(kernels)} kernels{t_tag}")

    if args.ours_only and len(kernels) >= 3:
        print_markdown_table(f"GEMM1{t_tag}", ["Ours Unfused", "Ours Fused SwiGLU"], [kernels[0], kernels[1]])
        print_markdown_table(f"GEMM2{t_tag}", ["Ours GEMM2"], [kernels[2]])
    elif (not args.ours_only) and len(kernels) >= 5:
        print_markdown_table(
            f"GEMM1{t_tag}: Ours vs Humming",
            ["Ours Unfused", "Ours Fused SwiGLU", "Humming GEMM1"],
            [kernels[0], kernels[1], kernels[3]],
        )
        print_markdown_table(
            f"GEMM2{t_tag}: Ours vs Humming",
            ["Ours GEMM2", "Humming GEMM2"],
            [kernels[2], kernels[4]],
        )
    else:
        labels = [f"Kernel #{i}" for i in range(len(kernels))]
        print_markdown_table(f"All Captured Kernels{t_tag}", labels, kernels)


if __name__ == "__main__":
    main()
