#!/usr/bin/env python3
"""SASS of fused Expression kernels, and of precompiled kernels in a library to compare them with. Read-only;
standard library + cuobjdump.

Fused kernels are compiled when a stage is stamped, so no build object holds them. A run with
THOR_FUSED_KERNEL_DUMP=<dump> in the environment writes each as it is loaded (EquationCompilerNvrtc.cpp):
  <dump>/fused_kernel.<hash>.cubin      the device code
  <dump>/fused_kernel.<hash>.cu         the source it was compiled from
  <dump>/fused_kernel.<hash>.occupancy  registers a thread, local bytes, blocks of 256 threads an SM holds, SMs
This tool reads such a directory and writes
  <out>/<label>.sass                 the full SASS listing (cuobjdump -sass),
  <out>/<label>.cu                   the source, and
  <out>/fused_sass_summary.csv       resources and the instruction mix of fp8_kr_sass.py,
and prints the summary. A label is fused_<form>_<hash>, the form read from the source: rows (one thread per view
element, BroadcastViewTilingRows), index_mapped (a scatter decoded per element), or other.

With --library it also lists precompiled kernels of a shared library whose (mangled) names contain --function, e.g.
the BoxIoU kernel a fused loss replaces: their SASS and resources go in the same summary, labelled lib_<n>.

Usage: fused_kernel_sass.py --dump DUMP_DIR --out OUT_DIR [--source-filter TEXT]
                            [--library libThor.so --function boxIouLossKernel [--max 4]]

--source-filter keeps the dumped kernels whose source contains TEXT (e.g. atanf for the CIoU loss).
Zip <out> and attach it. Requires cuobjdump on PATH.
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

from fp8_kr_sass import MIX, mix, parse_resources, parse_sass, run

SUMMARY = "fused_sass_summary.csv"
OCCUPANCY = ("registers", "local_bytes", "blocks_per_sm", "sm_count")
OUTPUT_STORE = re.compile(r"\bout(\d+)\[")


def occupancy(path):
    found = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            found[key.strip()] = value.strip()
    return {column: found.get(column, "") for column in OCCUPANCY}


def form_of(source):
    if "source_idx_0" in source:
        return "rows"
    if "svbw_" in source:
        return "index_mapped"
    return "other"


def rows_of(listing_text, resources, base):
    rows = []
    listing = []
    for function, lines in parse_sass(listing_text).items():
        listing += [f"// Function {function}"] + lines
        row = dict(base)
        row["function"] = function
        row.update({k: resources.get(function, {}).get(k, "") for k in ("reg", "stack", "local", "shared")})
        counts = mix(lines)
        row["instructions"] = counts["instructions"]
        row.update({column: counts[column] for column in MIX})
        rows.append(row)
    return rows, listing


def library_functions(library, needle):
    """Mangled names of the library's device functions that contain needle, from cuobjdump -res-usage."""
    text = run(["cuobjdump", "-res-usage", str(library)])
    names = []
    for line in text.splitlines():
        match = re.search(r"Function\s+(\S+):\s*$", line)
        if match and needle in match.group(1) and match.group(1) not in names:
            names.append(match.group(1))
    return names, parse_resources(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True, help="the directory THOR_FUSED_KERNEL_DUMP named")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-filter", default="", help="keep dumped kernels whose source contains this text")
    parser.add_argument("--library", type=Path, help="a shared library holding precompiled kernels to compare")
    parser.add_argument("--function", default="", help="substring of the library kernels' mangled names")
    parser.add_argument("--max", type=int, default=4, help="most library kernels listed")
    args = parser.parse_args()
    if shutil.which("cuobjdump") is None:
        sys.exit("cuobjdump not found on PATH")
    cubins = sorted(args.dump.glob("*.cubin"))
    if not cubins:
        sys.exit(f"no *.cubin in {args.dump} (run with THOR_FUSED_KERNEL_DUMP={args.dump})")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cubin in cubins:
        source_path = cubin.with_suffix(".cu")
        source = source_path.read_text() if source_path.exists() else ""
        if args.source_filter not in source:
            continue
        label = f"fused_{form_of(source)}_{cubin.stem.split('.')[-1][:8]}"
        base = {"label": label, "form": form_of(source), "outputs": len(set(OUTPUT_STORE.findall(source)))}
        base.update(occupancy(cubin.with_suffix(".occupancy")))
        resources = parse_resources(run(["cuobjdump", "-res-usage", str(cubin)]))
        found, listing = rows_of(run(["cuobjdump", "-sass", str(cubin)]), resources, base)
        if not found:
            sys.exit(f"no function in {cubin}")
        rows += found
        (args.out / f"{label}.sass").write_text("\n".join(listing) + "\n")
        (args.out / f"{label}.cu").write_text(source)

    if args.library is not None:
        if not args.function:
            sys.exit("--library needs --function")
        names, resources = library_functions(args.library, args.function)
        if not names:
            sys.exit(f"no device function containing '{args.function}' in {args.library}")
        for n, name in enumerate(names[: args.max]):
            label = f"lib_{n}"
            base = {"label": label, "form": "library", "outputs": "", "registers": "", "local_bytes": "", "blocks_per_sm": "",
                    "sm_count": ""}
            found, listing = rows_of(run(["cuobjdump", "-sass", "-fun", name, str(args.library)]), resources, base)
            for row in found:
                row["function"] = name
            rows += found
            (args.out / f"{label}.sass").write_text(f"// {name}\n" + "\n".join(listing) + "\n")

    if not rows:
        sys.exit(f"no kernel matching '{args.source_filter}' in {args.dump}")
    columns = (["label", "form", "outputs", "function", "reg", "stack", "local", "shared"] + list(OCCUPANCY) + ["instructions"] +
               list(MIX))
    with open(args.out / SUMMARY, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"# {len(rows)} functions; listings and {SUMMARY} in {args.out}")
    shown = ["label", "outputs", "reg", "local", "blocks_per_sm", "instructions"] + list(MIX)
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in shown}
    print("  ".join(c.ljust(widths[c]) if c == "label" else c.rjust(widths[c]) for c in shown))
    for r in rows:
        print("  ".join((str(r.get(c, "")) or "-").ljust(widths[c]) if c == "label" else (str(r.get(c, "")) or "-").rjust(widths[c])
                        for c in shown))
        if r["form"] == "library":
            print(f"    {r['function']}")


if __name__ == "__main__":
    main()
