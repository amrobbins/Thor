#!/usr/bin/env python3
"""Before / after comparison for the rounding work's performance spot check.

Reads the CSVs that the same benchmarks wrote in a build before the rounding work (the 1735 tree) and in the current
build, joins them case by case, and prints the after / before ratio of each case's bandwidth (above 1 is faster).

  compare_rounding_ab.py BEFORE_DIR AFTER_DIR [--threshold 0.03]

Each directory holds any of:
  census.csv          thor_fused_kernel_census (stdout), keyed by family and case; compulsory TB/s. Registers and
                      local bytes per thread are compared too: a change there means the emitted code changed.
  type_converter.csv  thor_type_converter_benchmark --csv, keyed by source, destination, variant and elements;
                      effective TB/s.
  optimizer.csv       thor_optimizer_update_benchmark --csv, keyed by optimizer, dtype and elements (rows of the
                      default rounding only); TB/s.

A case whose ratio is outside 1 +- threshold is flagged with '<<' (slower) or '>>' (faster). Single runs of fast
kernels vary by a few percent, so a flagged case is worth a rerun before it is worth a look.
"""

import argparse
import csv
import io
import math
import os
import sys


def read_csv(path):
    with open(path, newline="") as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    return list(csv.DictReader(io.StringIO("".join(lines))))


def geomean(values):
    values = [v for v in values if v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def compare(title, before_rows, after_rows, key_fn, metric_fn, extra_fn, threshold):
    before = {key_fn(r): r for r in before_rows}
    after = {key_fn(r): r for r in after_rows}
    keys = [k for k in after if k in before]
    missing = len([k for k in after if k not in before]) + len([k for k in before if k not in after])
    print(f"\n== {title}: {len(keys)} cases in both" + (f" ({missing} in only one)" if missing else ""))
    if not keys:
        return []
    ratios = []
    flagged = []
    width = max(len(" ".join(k)) for k in keys)
    print(f"{'case':<{width}}  {'before TB/s':>11}  {'after TB/s':>10}  {'after/before':>12}  notes")
    for k in keys:
        b = metric_fn(before[k])
        a = metric_fn(after[k])
        if not (b > 0 and a > 0):
            continue
        ratio = a / b
        ratios.append(ratio)
        mark = "<<" if ratio < 1 - threshold else (">>" if ratio > 1 + threshold else "")
        notes = extra_fn(before[k], after[k]) if extra_fn else ""
        if mark or notes:
            flagged.append((k, ratio))
        print(f"{' '.join(k):<{width}}  {b:11.3f}  {a:10.3f}  {ratio:12.3f}  {mark} {notes}".rstrip())
    slower = sum(1 for r in ratios if r < 1 - threshold)
    faster = sum(1 for r in ratios if r > 1 + threshold)
    print(f"-- geometric mean after/before {geomean(ratios):.3f}; min {min(ratios):.3f}, max {max(ratios):.3f}; "
          f"{slower} slower and {faster} faster than {threshold:.0%}")
    return flagged


def census_extra(before, after):
    notes = []
    for column, label in (("registers_per_thread", "regs"), ("local_bytes_per_thread", "local"), ("selected_path", "path")):
        if before.get(column) != after.get(column):
            notes.append(f"{label} {before.get(column)}->{after.get(column)}")
    return ", ".join(notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--threshold", type=float, default=0.03)
    args = parser.parse_args()

    flagged = []
    path = lambda d, name: os.path.join(d, name)
    if os.path.exists(path(args.before, "census.csv")) and os.path.exists(path(args.after, "census.csv")):
        flagged += compare("fused kernels (census, compulsory TB/s)",
                           read_csv(path(args.before, "census.csv")),
                           read_csv(path(args.after, "census.csv")),
                           lambda r: (r["family"], r["case"]),
                           lambda r: float(r["compulsory_gb_s"]) / 1000.0,
                           census_extra,
                           args.threshold)
    if os.path.exists(path(args.before, "type_converter.csv")) and os.path.exists(path(args.after, "type_converter.csv")):
        flagged += compare("type conversion (effective TB/s)",
                           read_csv(path(args.before, "type_converter.csv")),
                           read_csv(path(args.after, "type_converter.csv")),
                           lambda r: (r["source_type"], r["destination_type"], r["variant"], r["elements"]),
                           lambda r: float(r["effective_gbps"]) / 1000.0,
                           None,
                           args.threshold)
    if os.path.exists(path(args.before, "optimizer.csv")) and os.path.exists(path(args.after, "optimizer.csv")):
        flagged += compare("optimizer update (TB/s)",
                           read_csv(path(args.before, "optimizer.csv")),
                           [r for r in read_csv(path(args.after, "optimizer.csv")) if r.get("rounding", "default") == "default"],
                           lambda r: (r["optimizer"], r["dtype"], r["elements"]),
                           lambda r: float(r["tb_per_s"]),
                           None,
                           args.threshold)
    print(f"\n{len(flagged)} flagged case(s) in all.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
