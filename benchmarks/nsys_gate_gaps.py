"""Where a gated measurement's time goes outside its batches' work, from an nsys capture's SQLite export.

A gated benchmark (thor_loss_step_benchmark, the block benchmarks) times from an event recorded after its gate kernel to one
recorded once the last batch is done. nsys_gpu_batch.py measures from the first launch after the gate to the end of the last.
This prints what lies between the two: the time from the gate's end to the first launch, the time from the last launch's
end to the host's return from waiting for it, and the CUDA calls the host made after the gate opened, with when the work
each one enqueued ran. Work the host enqueued after the gate opened means the GPU waited for the host.

  nsys profile --trace=cuda --force-overwrite=true -o NAME <benchmark> --repeats 1 ...
  nsys export --type=sqlite --force-overwrite=true -o NAME.sqlite NAME.nsys-rep
  python3 benchmarks/nsys_gate_gaps.py NAME.sqlite

Usage: python3 benchmarks/nsys_gate_gaps.py capture.sqlite [--batches 16] [--calls 40]
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from dataclasses import dataclass

GATE = "smallNetworkGateKernel"
COPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
# The calls that put work or an ordering into a stream, and those that wait for the GPU.
ENQUEUES = re.compile(r"^(cuda(Launch|Memcpy|Memset|EventRecord|StreamWaitEvent|LaunchHostFunc|GraphLaunch)|"
                      r"cu(Launch|Memcpy|Memset|EventRecord|StreamWaitEvent|LaunchHostFunc|GraphLaunch))")
WAITS = re.compile(r"^(cuda(EventSynchronize|StreamSynchronize|DeviceSynchronize|EventElapsedTime)|"
                   r"cu(EventSynchronize|StreamSynchronize|CtxSynchronize|EventElapsedTime))")


@dataclass
class Work:
    start: int  # ns
    end: int
    stream: int
    name: str
    correlation: int | None


@dataclass
class Call:
    start: int
    end: int
    thread: int
    name: str
    correlation: int | None


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def load(path: str) -> tuple[list[Work], list[Call]]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    work: list[Work] = []
    kernel = _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    if kernel:
        correlation = "correlationId" if "correlationId" in kernel else "NULL"
        for start, end, stream, name, corr in db.execute(
                f"SELECT start, end, streamId, demangledName, {correlation} FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            work.append(Work(start, end, stream, strings.get(name, str(name)), corr))
    copy = _columns(db, "CUPTI_ACTIVITY_KIND_MEMCPY")
    if copy:
        correlation = "correlationId" if "correlationId" in copy else "NULL"
        for start, end, stream, size, kind, corr in db.execute(
                f"SELECT start, end, streamId, bytes, copyKind, {correlation} FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            work.append(Work(start, end, stream, f"[copy {COPY_KINDS.get(kind, kind)} {size} bytes]", corr))
    memset = _columns(db, "CUPTI_ACTIVITY_KIND_MEMSET")
    if memset:
        correlation = "correlationId" if "correlationId" in memset else "NULL"
        for start, end, stream, size, corr in db.execute(
                f"SELECT start, end, streamId, bytes, {correlation} FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            work.append(Work(start, end, stream, f"[memset {size} bytes]", corr))
    calls: list[Call] = []
    # The runtime's calls and the driver's (an NVRTC kernel is launched through cuLaunchKernel), wherever nsys put them.
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        columns = _columns(db, table)
        if not columns:
            continue
        thread = "globalTid" if "globalTid" in columns else "0"
        correlation = "correlationId" if "correlationId" in columns else "NULL"
        for start, end, tid, name, corr in db.execute(f"SELECT start, end, {thread}, nameId, {correlation} FROM {table}"):
            calls.append(Call(start, end, tid, re.sub(r"_v\d+$", "", strings.get(name, str(name))), corr))
    db.close()
    return sorted(work, key=lambda w: (w.start, w.end)), sorted(calls, key=lambda c: (c.start, c.end))


def gaps(work: list[Work], calls: list[Call]) -> dict:
    """The gate's end, and what the timed span holds around the batches' work, in ns from the gate's end."""
    gates = [w for w in work if GATE in w.name]
    if not gates:
        raise ValueError("no gate kernel in the capture")
    gate = gates[-1]
    opened = gate.end
    after = [w for w in work if w.start >= opened]
    if not after:
        raise ValueError("nothing ran on the GPU after the gate")
    last_end = max(w.end for w in after)
    enqueued_after = [c for c in calls if c.start >= opened and ENQUEUES.match(c.name)]
    # The host's wait for the measurement: the first wait that returns after the last work ends.
    waits = [c for c in calls if WAITS.match(c.name) and c.end >= last_end]
    gate_call = next((c for c in calls if c.correlation is not None and c.correlation == gate.correlation), None)
    return {
        "gate": gate,
        "gate_call": gate_call,
        "opened": opened,
        "work": after,
        "head": after[0].start - opened,
        "span": last_end - after[0].start,
        "last_end": last_end,
        "enqueued_after": enqueued_after,
        "enqueues_before": sum(1 for c in calls if c.start < opened and ENQUEUES.match(c.name) and
                               (gate_call is None or c.start >= gate_call.start)),
        "wait": waits[0] if waits else None,
    }


def report(path: str, batches: int, shown_calls: int) -> str:
    work, calls = load(path)
    g = gaps(work, calls)
    opened = g["opened"]
    us = lambda ns: ns / 1000.0  # noqa: E731
    by_correlation = {w.correlation: w for w in work if w.correlation is not None}
    lines = [f"{path}: times in us from the gate's end"]
    gate = g["gate"]
    launched = f"launched at {us(g['gate_call'].start - opened):+.1f}, " if g["gate_call"] else ""
    lines.append(f"  gate         {launched}ran {us(gate.end - gate.start):.1f}")
    lines.append(f"  first work   {us(g['head']):+.1f}   (the timed span's head, outside nsys_gpu_batch.py's span)")
    lines.append(f"  work         {len(g['work'])} launches, {us(g['span']):.1f} from first to last, {us(g['span']) / batches:.1f} a batch")
    if g["wait"] is not None:
        wait = g["wait"]
        lines.append(f"  host's wait  {wait.name} from {us(wait.start - opened):+.1f}, returned {us(wait.end - g['last_end']):.1f} after the "
                     "last work ended")
    else:
        lines.append("  host's wait  none found after the last work")
    lines.append(f"  host calls that enqueue: {g['enqueues_before']} from the gate's launch to its end, {len(g['enqueued_after'])} after it")
    if calls:
        lines.append("")
        lines.append("  calls after the gate's end that enqueue, and when their work ran:")
        lines.append("        at      us  thread  call                      work starts  work")
        for c in g["enqueued_after"][:shown_calls]:
            w = by_correlation.get(c.correlation)
            ran = f"{us(w.start - opened):+10.1f}  {w.name[:60]} (stream {w.stream})" if w else ""
            lines.append(f"  {us(c.start - opened):+8.1f} {us(c.end - c.start):7.1f}  {c.thread % 100000:6d}  {c.name[:24]:<24}  {ran}")
        if len(g["enqueued_after"]) > shown_calls:
            lines.append(f"  ... {len(g['enqueued_after']) - shown_calls} more")
    lines.append("")
    lines.append("  the first 8 launches after the gate:")
    calls_by_correlation = {c.correlation: c for c in calls if c.correlation is not None}
    for w in g["work"][:8]:
        c = calls_by_correlation.get(w.correlation)
        host = f"enqueued at {us(c.start - opened):+.1f}" if c else ""
        lines.append(f"  {us(w.start - opened):+8.1f} {us(w.end - w.start):6.2f}  stream {w.stream:3d}  {w.name[:70]}  {host}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite")
    parser.add_argument("--batches", type=int, default=16, help="the batches captured (what the benchmark printed)")
    parser.add_argument("--calls", type=int, default=40, help="the calls after the gate's end to list")
    args = parser.parse_args(argv)
    try:
        print(report(args.sqlite, max(1, args.batches), args.calls))
    except ValueError as error:
        print(f"{args.sqlite}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
