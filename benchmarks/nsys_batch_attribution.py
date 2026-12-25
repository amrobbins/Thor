"""Takes a placed network's "other" time apart, from an nsys capture of thor_transformer_block_benchmark --attribute.

The benchmark's "other" is the gated batch's GPU time less the sum of every layer's stamped plans, each timed by itself.
This reads one capture that holds both: the gated batches, then each layer's plans alone in NVTX ranges
("alone <block>.<layer> <fwd|bwd> x<runs>"). Its GPU work (kernels, copies, memsets) is matched by name: a kernel the
batch launches as often as the plans alone do is the plans'; launches past that are work no plan run alone does.

  nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \\
      -o NAME ./thor_transformer_block_benchmark --blocks=llama --layouts=fp8 --profile=train --attribute
  nsys export --type=sqlite --force-overwrite=true -o NAME.sqlite NAME.nsys-rep
  python3 benchmarks/nsys_batch_attribution.py NAME.sqlite

Prints, in us a batch:
  span                    the gated batches' GPU time (the benchmark's train_us or infer_us, measured here)
  plans alone             the ranges' GPU spans a run, summed (the per-layer table's sum)
  other                   span less plans alone, and its parts, which add up to it:
    work no plan does     launches the plans alone do not make (fanout sums, the rivet, the input slots' copies, the
                          loss, a fused group's kernel in place of its stages' own)
    the plans' kernels in the batch, less alone
                          the same launches, slower (+) or faster (-) in the batch: what is in the L2, other streams
    plan work not in the batch
                          launches the plans alone make and the batch does not (a fused group's stages), less
    idle                  time in the batch with nothing on the GPU
    overlap               less: work on two streams at once, counted once in the span
    gaps alone            less: the plans' time alone between their own kernels
and the largest entries of the first three, by name, with the layers whose plans launch them.

Usage: python3 benchmarks/nsys_batch_attribution.py capture.sqlite [--batches N] [--top 25] [--name-width 90]
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field

from nsys_gpu_batch import GATE, Work, busy_ns, load, short

ALONE = re.compile(r"^alone (\S+) (fwd|bwd) x(\d+)$")
GATED = re.compile(r"^gated batches (\d+)$")


@dataclass
class Range:
    start: int
    end: int
    layer: str  # "<layer> <pass>", the block's number left out: equal blocks launch the same kernels
    runs: int


@dataclass
class Tally:
    ns: float = 0.0
    launches: float = 0.0
    layers: set[str] = field(default_factory=set)


def key(w: Work) -> str:
    """What launches are matched by: a kernel's name, a copy's or a memset's kind and size."""
    return f"{w.name} {w.size}" if w.name.startswith("[") else w.name


def nvtx(path: str) -> tuple[list[Range], int | None]:
    """The alone ranges, in order, and the gated batches the benchmark marked (None without its mark)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "NVTX_EVENTS" not in tables:
            return [], None
        strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
        columns = {row[1] for row in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
        text_id = "textId" if "textId" in columns else "NULL"
        ranges: list[Range] = []
        batches = None
        for start, end, text, tid in db.execute(f"SELECT start, end, text, {text_id} FROM NVTX_EVENTS ORDER BY start"):
            label = text if text is not None else strings.get(tid, "")
            gated = GATED.match(label or "")
            if gated:
                batches = int(gated.group(1))
                continue
            alone = ALONE.match(label or "")
            if alone and end is not None and end > start:
                layer = alone.group(1).split(".", 1)[-1]
                ranges.append(Range(start, end, f"{layer} {alone.group(2)}", int(alone.group(3))))
        return ranges, batches
    finally:
        db.close()


def attribute(work: list[Work], ranges: list[Range], batches: int) -> dict:
    """The parts of "other", us a batch, and the tallies by key behind them."""
    gates = [w for w in work if GATE in w.name]
    opened = gates[-1].end if gates else (work[0].start if work else 0)
    closed = ranges[0].start if ranges else max((w.end for w in work), default=opened)
    batch = [w for w in work if opened <= w.start < closed]
    if not batch:
        raise ValueError("no GPU work between the gate and the first alone range")

    span = max(w.end for w in batch) - batch[0].start
    busy = busy_ns(batch)
    in_batch: dict[str, Tally] = defaultdict(Tally)
    for w in batch:
        tally = in_batch[key(w)]
        tally.ns += (w.end - w.start) / batches
        tally.launches += 1.0 / batches

    alone: dict[str, Tally] = defaultdict(Tally)
    alone_spans = 0.0
    for r in ranges:
        inside = [w for w in work if r.start <= w.start < r.end]
        if not inside:
            continue
        alone_spans += (max(w.end for w in inside) - min(w.start for w in inside)) / r.runs
        for w in inside:
            tally = alone[key(w)]
            tally.ns += (w.end - w.start) / r.runs
            tally.launches += 1.0 / r.runs
            tally.layers.add(r.layer)
    # A run's span holds its first launch to its last: the gaps between runs are no part of a run.
    alone_durations = sum(t.ns for t in alone.values())

    extra: dict[str, Tally] = {}
    slower: dict[str, tuple[Tally, float, float]] = {}  # key -> (tally in the batch, matched ns there, matched ns alone)
    missing: dict[str, Tally] = {}
    for name in set(in_batch) | set(alone):
        b = in_batch.get(name, Tally())
        a = alone.get(name, Tally())
        matched = min(b.launches, a.launches)
        if b.launches > matched + 1e-9:
            share = (b.launches - matched) / b.launches
            extra[name] = Tally(b.ns * share, b.launches - matched, a.layers)
        if a.launches > matched + 1e-9:
            share = (a.launches - matched) / a.launches
            missing[name] = Tally(a.ns * share, a.launches - matched, a.layers)
        if matched > 1e-9:
            slower[name] = (Tally(0.0, matched, a.layers), b.ns * matched / b.launches, a.ns * matched / a.launches)

    durations = sum(t.ns for t in in_batch.values())
    parts = {
        "span": span / batches,
        "plans alone": alone_spans,
        "work no plan does": sum(t.ns for t in extra.values()),
        "the plans' kernels in the batch, less alone": sum(m - a for _, m, a in slower.values()),
        "plan work not in the batch": -sum(t.ns for t in missing.values()),
        "idle": (span - busy) / batches,
        "overlap": -(durations - busy / batches),
        "gaps alone": -(alone_spans - alone_durations),
    }
    parts["other"] = parts["span"] - parts["plans alone"]
    return {"parts": parts, "extra": extra, "slower": slower, "missing": missing}


def us(ns: float) -> str:
    return f"{ns / 1000.0:9.1f}"


def layers_of(tally: Tally, limit: int = 3) -> str:
    names = sorted(tally.layers)
    if not names:
        return "-"
    return ", ".join(names[:limit]) + (f" +{len(names) - limit}" if len(names) > limit else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite")
    parser.add_argument("--batches", type=int, help="the gated batches, where the capture has no mark of them")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--name-width", type=int, default=90)
    args = parser.parse_args(argv)

    ranges, marked = nvtx(args.sqlite)
    batches = args.batches or marked
    if not batches:
        parser.error("the capture has no 'gated batches N' mark: give --batches")
    if not ranges:
        print("the capture has no 'alone ...' ranges: was it --attribute, with nsys tracing nvtx?", file=sys.stderr)
        return 1
    result = attribute(load(args.sqlite), ranges, batches)
    p = result["parts"]

    print(f"{args.sqlite}: {batches} batches, {len(ranges)} plans alone; us a batch")
    for part in ["span", "plans alone", "other"]:
        print(f"  {part:<48} {us(p[part])}")
    order = ["work no plan does", "the plans' kernels in the batch, less alone", "plan work not in the batch", "idle",
             "overlap", "gaps alone"]
    for part in order:
        print(f"    {part:<46} {us(p[part])}")
    total = sum(p[part] for part in order)
    print(f"    {'(the parts added)':<46} {us(total)}")

    print(f"\nwork no plan does (largest {args.top}): us a batch, launches a batch, the layers whose plans launch it alone too")
    for name, t in sorted(result["extra"].items(), key=lambda item: -item[1].ns)[: args.top]:
        print(f"  {us(t.ns)} {t.launches:7.2f}  {short(name, args.name_width)}  [{layers_of(t)}]")

    print(f"\nthe plans' kernels, in the batch less alone (largest {args.top} either way): difference, batch, alone, launches")
    rows = sorted(result["slower"].items(), key=lambda item: -abs(item[1][1] - item[1][2]))[: args.top]
    for name, (t, batch_ns, alone_ns) in rows:
        print(f"  {us(batch_ns - alone_ns)} {us(batch_ns)} {us(alone_ns)} {t.launches:7.2f}  {short(name, args.name_width)}  "
              f"[{layers_of(t)}]")

    print(f"\nplan work not in the batch (largest {args.top}): us a batch alone, launches")
    for name, t in sorted(result["missing"].items(), key=lambda item: -item[1].ns)[: args.top]:
        print(f"  {us(t.ns)} {t.launches:7.2f}  {short(name, args.name_width)}  [{layers_of(t)}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
