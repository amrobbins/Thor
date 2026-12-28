"""What one batch runs on the GPU, from an nsys capture's SQLite export.

For the captures of the block benchmarks' --profile (thor_transformer_block_benchmark, thor_conv_block_benchmark): their
gated batches back to back, and the gate kernel once in front.

  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -o NAME <benchmark> --profile=train
  nsys export --type=sqlite --force-overwrite=true -o NAME.sqlite NAME.nsys-rep
  python3 benchmarks/nsys_gpu_batch.py NAME.sqlite

Prints, per batch: the GPU's busy time (the union of everything running on it) and idle time; every kernel, copy and memset
by name and size with its launches and time; and one batch from the middle of the capture in the order it ran (when each
started, how long it took, its stream, and the gap in front of it when the GPU was idle).

With --every-gate, for a capture of a whole gated benchmark (thor_loss_step_benchmark --repeats 1 under
nsys profile --trace=cuda): a line a gate, in the order the cases ran, with its batches' span, GPU busy and idle time a
batch and its longest kernel. A case whose time the benchmark reports high while its line here is not was not slow on the
GPU.

Usage: python3 benchmarks/nsys_gpu_batch.py capture.sqlite [--batches 16] [--name-width 90] [--no-sequence] [--every-gate]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass

GATE = "smallNetworkGateKernel"
COPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}


@dataclass
class Work:
    start: int  # ns
    end: int
    stream: int
    name: str
    size: str


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def load(path: str) -> list[Work]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    work: list[Work] = []
    if _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL"):
        for start, end, stream, name, gx, gy, gz, bx, by, bz in db.execute(
            "SELECT start, end, streamId, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            grid = gx * gy * gz
            work.append(Work(start, end, stream, strings.get(name, str(name)), f"grid {grid} block {bx * by * bz}"))
    if _columns(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        for start, end, stream, size, kind in db.execute(
            "SELECT start, end, streamId, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ):
            work.append(Work(start, end, stream, f"[copy {COPY_KINDS.get(kind, kind)}]", f"{size} bytes"))
    if _columns(db, "CUPTI_ACTIVITY_KIND_MEMSET"):
        for start, end, stream, size in db.execute("SELECT start, end, streamId, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            work.append(Work(start, end, stream, "[memset]", f"{size} bytes"))
    # Without --cuda-graph-trace=node a graph is one row of its own, its kernels not listed.
    if _columns(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        for start, end, stream in db.execute("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
            work.append(Work(start, end, stream, "[CUDA graph, not traced by node]", ""))
    db.close()
    return sorted(work, key=lambda w: (w.start, w.end))


def after_last_gate(work: list[Work]) -> list[Work]:
    """The work after the last gate kernel's end: a retry gates again, and only its batches are the timed ones."""
    gates = [w for w in work if GATE in w.name]
    if not gates:
        print("warning: no gate kernel in the capture; every row is counted", file=sys.stderr)
        return work
    opened = gates[-1].end
    return [w for w in work if w.start >= opened]


def gated_runs(work: list[Work], pause_ns: int = 500_000) -> list[list[Work]]:
    """The work of each gated run, a list a gate kernel: from the gate's end to the next gate or the GPU's first pause longer
    than `pause_ns` (the host has drained the run, and goes on to place the next case)."""
    gates = [w for w in work if GATE in w.name]
    runs: list[list[Work]] = []
    for n, gate in enumerate(gates):
        until = gates[n + 1].start if n + 1 < len(gates) else None
        run: list[Work] = []
        reached = None
        for w in work:
            if w.start < gate.end or GATE in w.name:
                continue
            if (until is not None and w.start >= until) or (reached is not None and w.start - reached > pause_ns):
                break
            run.append(w)
            reached = w.end if reached is None else max(reached, w.end)
        runs.append(run)
    return runs


def gate_line(number: int, run: list[Work], batches: int, name_width: int) -> str:
    if not run:
        return f"gate {number:3d}: nothing ran after it"
    span = max(w.end for w in run) - run[0].start
    busy = busy_ns(run)
    per_batch = 1000.0 * batches
    totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for w in run:
        total = totals[(w.name, w.size)]
        total[0] += w.end - w.start
        total[1] += 1
    (name, size), (ns, count) = max(totals.items(), key=lambda item: item[1][0])
    return (f"gate {number:3d}: per batch {span / per_batch:7.1f} us, GPU busy {busy / per_batch:7.1f}, idle {(span - busy) / per_batch:6.1f}, "
            f"{len(run) / batches:5.2f} launches; longest {ns / 1000.0 / count:7.2f} us each  {short(name, name_width)}  {size}")


def before_alone_runs(path: str, work: list[Work]) -> list[Work]:
    """The work before thor_transformer_block_benchmark --attribute's first "alone ..." NVTX range: what comes after it
    is the layers' plans run by themselves (nsys_batch_attribution.py reads those)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        if not _columns(db, "NVTX_EVENTS"):
            return work
        text = "COALESCE(text, (SELECT value FROM StringIds WHERE id = textId))" if "textId" in _columns(db, "NVTX_EVENTS") else "text"
        (first,) = db.execute(f"SELECT MIN(start) FROM NVTX_EVENTS WHERE {text} LIKE 'alone %'").fetchone()
    finally:
        db.close()
    return work if first is None else [w for w in work if w.start < first]


def busy_ns(work: list[Work]) -> int:
    busy, reached = 0, None
    for w in work:
        if reached is None or w.start > reached:
            busy += w.end - w.start
            reached = w.end
        elif w.end > reached:
            busy += w.end - reached
            reached = w.end
    return busy


def short(name: str, width: int) -> str:
    return name if len(name) <= width else name[: width - 3] + "..."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite")
    parser.add_argument("--batches", type=int, default=16, help="the batches captured (what the benchmark printed)")
    parser.add_argument("--name-width", type=int, default=90)
    parser.add_argument("--no-sequence", action="store_true")
    parser.add_argument("--every-gate", action="store_true", help="a line for each gated run of the capture, not the last one in full")
    args = parser.parse_args(argv)
    if args.batches < 1:
        parser.error("--batches must be positive")

    if args.every_gate:
        runs = gated_runs(load(args.sqlite))
        if not runs:
            print("no gate kernel in the capture", file=sys.stderr)
            return 1
        for number, run in enumerate(runs, start=1):
            print(gate_line(number, run, args.batches, args.name_width))
        return 0

    work = before_alone_runs(args.sqlite, after_last_gate(load(args.sqlite)))
    if not work:
        print("nothing ran on the GPU after the gate", file=sys.stderr)
        return 1
    span = max(w.end for w in work) - work[0].start
    busy = busy_ns(work)
    per_batch = 1000.0 * args.batches
    print(f"{args.sqlite}: {args.batches} batches; per batch {span / per_batch:.1f} us, GPU busy {busy / per_batch:.1f}, "
          f"idle {(span - busy) / per_batch:.1f}, {len(work) / args.batches:.2f} launches")

    totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for w in work:
        total = totals[(w.name, w.size)]
        total[0] += w.end - w.start
        total[1] += 1
    print(f"\n{'us/batch':>9} {'launches':>9} {'us each':>9}  what")
    for (name, size), (ns, count) in sorted(totals.items(), key=lambda item: -item[1][0]):
        print(f"{ns / per_batch:9.2f} {count / args.batches:9.2f} {ns / 1000.0 / count:9.2f}  {short(name, args.name_width)}  {size}")

    if args.no_sequence:
        return 0
    if len(work) % args.batches != 0:
        print(f"\nthe {len(work)} launches are not a whole number a batch: the slice below may not be one batch exactly")
    each = len(work) // args.batches
    middle = args.batches // 2
    batch = work[middle * each : (middle + 1) * each]
    if not batch:
        return 0
    print(f"\none batch in order ({each} launches; consecutive starts, so a batch's edges may share it with its neighbours)")
    print(f"{'at us':>9} {'us':>8} {'idle':>6} {'stream':>6}  what")
    reached = max((w.end for w in work[: middle * each]), default=batch[0].start)
    for w in batch:
        idle = max(0, w.start - reached) / 1000.0
        print(f"{(w.start - batch[0].start) / 1000.0:9.1f} {(w.end - w.start) / 1000.0:8.2f} {idle:6.1f} {w.stream:6d}  "
              f"{short(w.name, args.name_width)}  {w.size}")
        reached = max(reached, w.end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
