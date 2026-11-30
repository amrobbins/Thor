"""Per-batch counts from an nsys capture of thor_small_network_step_benchmark --profile.

Runs `nsys stats` on the report (CUDA API, GPU kernel, GPU memory-operation and NVTX summaries over the captured
pipelined window) and divides by the number of "submit" NVTX ranges, so every figure is per training batch:

  host: CUDA API calls a batch by name and the time the submitting thread spent inside them, against the submit's own
        time (NVTX), which leaves Thor's host code (the rest of the submit) as the difference
  GPU:  kernels and memory operations a batch, by name, with their summed GPU time

Usage: python3 benchmarks/small_network_nsys_per_batch.py small_step.nsys-rep [--top 25]
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

REPORTS = {
    "api": ["cuda_api_sum", "cudaapisum"],
    "kern": ["cuda_gpu_kern_sum", "gpukernsum"],
    "mem": ["cuda_gpu_mem_time_sum", "gpumemtimesum"],
    "nvtx": ["nvtx_sum", "nvtxsum", "nvtxppsum"],
}


def _column(header: list[str], *needles: str) -> int:
    lowered = [h.lower() for h in header]
    for needle in needles:
        for i, h in enumerate(lowered):
            if needle in h:
                return i
    raise KeyError(f"no column like {needles} in {header}")


def _read(report: Path, names: list[str], workdir: Path) -> list[dict]:
    for name in names:
        prefix = workdir / "stats"
        completed = subprocess.run(
            ["nsys", "stats", "--force-export=true", "--format", "csv", "--report", name, "--output", str(prefix),
             str(report)],
            capture_output=True,
            text=True,
        )
        matches = sorted(workdir.glob(f"stats_{name}*.csv"))
        if completed.returncode != 0 or not matches:
            continue
        with open(matches[0], newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            return []
        header, body = rows[0], rows[1:]
        try:
            total = _column(header, "total time")
            count = _column(header, "num calls", "instances", "count")
            label = _column(header, "name", "operation", "range")
        except KeyError:
            continue
        out = []
        for r in body:
            if len(r) <= max(total, count, label):
                continue
            try:
                out.append({"name": r[label], "total_ns": float(r[total]), "count": float(r[count])})
            except ValueError:
                continue
        return out
    print(f"warning: none of the reports {names} could be read from {report}", file=sys.stderr)
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = {key: _read(args.report, names, work) for key, names in REPORTS.items()}

    submits = [r for r in data["nvtx"] if r["name"].lstrip(":").strip() == "submit"]
    if not submits:
        print("no 'submit' NVTX ranges found: was the benchmark run with --profile under "
              "nsys --trace=cuda,nvtx --capture-range=cudaProfilerApi?", file=sys.stderr)
        return 1
    batches = submits[0]["count"]
    submit_us = submits[0]["total_ns"] / batches / 1000.0
    print(f"{batches:.0f} batches captured; submit (NVTX) {submit_us:.2f} us a batch on the host")

    api = sorted(data["api"], key=lambda r: -r["total_ns"])
    # The slot waits happen outside the submit: their synchronize calls are not submit time.
    in_submit = [r for r in api if "synchronize" not in r["name"].lower()]
    api_us = sum(r["total_ns"] for r in in_submit) / batches / 1000.0
    api_calls = sum(r["count"] for r in in_submit) / batches
    print(f"\nhost: {api_calls:.1f} CUDA API calls a batch inside the submit, {api_us:.2f} us in them; the rest of the "
          f"submit, about {max(0.0, submit_us - api_us):.2f} us, is Thor's own host code (synchronize calls are the slot "
          f"waits, outside the submit)")
    print(f"  {'calls/batch':>11} {'us/batch':>9} {'us/call':>8}  name")
    for r in api[: args.top]:
        print(f"  {r['count'] / batches:11.2f} {r['total_ns'] / batches / 1000.0:9.2f} "
              f"{r['total_ns'] / max(r['count'], 1.0) / 1000.0:8.2f}  {r['name']}")

    kern = sorted(data["kern"], key=lambda r: -r["total_ns"])
    mem = sorted(data["mem"], key=lambda r: -r["total_ns"])
    kern_us = sum(r["total_ns"] for r in kern) / batches / 1000.0
    kern_n = sum(r["count"] for r in kern) / batches
    mem_us = sum(r["total_ns"] for r in mem) / batches / 1000.0
    mem_n = sum(r["count"] for r in mem) / batches
    print(f"\nGPU: {kern_n:.1f} kernels a batch ({kern_us:.2f} us of kernel time), {mem_n:.1f} memory operations "
          f"({mem_us:.2f} us); busy time, not the critical path: compare with the benchmark's gated GPU time")
    print(f"  {'n/batch':>8} {'us/batch':>9} {'us/each':>8}  name")
    for r in (kern[: args.top] + mem):
        print(f"  {r['count'] / batches:8.2f} {r['total_ns'] / batches / 1000.0:9.2f} "
              f"{r['total_ns'] / max(r['count'], 1.0) / 1000.0:8.2f}  {r['name'][:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
