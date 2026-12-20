#!/usr/bin/env python3
"""SASS capture of the JIT direct Conv1d kernels. Read-only on the dump; standard library + cuobjdump.

The kernels of Utilities/Expression/DirectConv1d.cpp are compiled when a stage is stamped, so no build object holds
them. A run with THOR_DIRECT_CONV1D_KERNEL_DUMP=<dump> in the environment writes each as it is loaded:
  <dump>/<kernel>.<hash>.cubin   the device code
  <dump>/<kernel>.<hash>.cu         the source it was compiled from
  <dump>/<kernel>.<hash>.occupancy  registers a thread, blocks the device holds of it on an SM, SMs, threads a block;
                                    for a kernel compiled with the register trim (the N-d kernels on ragged rows,
                                    unless THOR_DIRECT_CONV_REGISTER_TRIM=0) also the blocks the trim's model of the
                                    register file gives it and the device's most blocks of that size
                                    (model_blocks_per_sm, block_limit), what a second link with fewer registers came
                                    to where there was one (trim_cap, trim_registers, trim_blocks_per_sm,
                                    trim_local_bytes, trim_kept), and for the second module where it was kept, which
                                    is dumped as a kernel of its own, what it was trimmed from
                                    (trimmed_from_registers, trimmed_from_blocks_per_sm)
This tool reads such a directory and writes
  <out>/<label>.sass             the full SASS listing (cuobjdump -sass),
  <out>/<label>.cu               the source, and
  <out>/conv1d_sass_summary.csv  what the source says of the kernel (dtype, channels, taps, stride, dilation, packet,
                                 pass, lanes) with its resources (registers, stack, local / spill, shared), the blocks
                                 an SM holds of it and the device's SMs, the instruction mix of fp8_kr_sass.py, and
                                 ldg_uncovered: the global loads of the innermost loops with fewer than five FP
                                 instructions listed between the load and the first read of its value. A kernel that issues a
                                 load ahead of the arithmetic it is not needed for has none; where the compiler has
                                 put the load beside its first use (a 16-bit value's decode), a thread waits there
                                 for the load with nothing else to do,
and prints the summary. Zip <out> and attach it. Requires cuobjdump on PATH.

Usage: conv1d_kernel_sass.py --dump DUMP_DIR --out OUT_DIR [--filter SUBSTRING]

--filter keeps the kernels whose label contains the substring (e.g. channels_last_backward, or c512_r31).
A label is <kernel without thor_direct_conv1d_>_<dtype>_c<channels>_r<taps>[_s<stride>][_d<dilation>]_<hash>.
"""

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

from fp8_kr_sass import MIX, mix, parse_resources, parse_sass, run

SUMMARY = "conv1d_sass_summary.csv"
OCCUPANCY = ("blocks_per_sm", "sm_count")
# A register trim's lines of the same file (empty without one).
TRIM = ("model_blocks_per_sm", "block_limit", "trim_cap", "trim_registers", "trim_blocks_per_sm", "trim_local_bytes",
        "trim_kept", "trimmed_from_registers", "trimmed_from_blocks_per_sm")
STORAGE = {"float": "fp32", "__nv_bfloat16": "bf16", "__half": "fp16"}
# "  constexpr long long CHANNELS = 512LL;" and the like: the kernel's constants.
CONSTANT = re.compile(r"^\s*constexpr\s+[\w ]+?\s+([A-Z][A-Z0-9_]*)\s*=\s*(-?\d+)", re.MULTILINE)
# The first pointer of the kernel's signature that is not the finish kernel's scratch: x, or dw.
SIGNATURE = re.compile(r"\bvoid\s+(\w+)\s*\(([^)]*)\)")
# What the summary names of a kernel, by the constant that holds it in any of the kernels' sources.
FIELDS = {
    "channels": ("CHANNELS",),
    "taps": ("TAPS",),
    "stride": ("STRIDE",),
    "dilation": ("DILATION",),
    "packet": ("PACKET",),
    "pass": ("PASS", "VALUES_PER_STEP"),
    "lane_slots": ("LANE_SLOTS",),
    "lanes_per_sum": ("LANES_PER_SUM", "LANES_PER_BLOCK"),
}


def describe(source):
    """What a kernel's source says of it: its name, the dtype of its first value pointer, and its constants."""
    constants = dict(CONSTANT.findall(source))
    name, dtype = "", ""
    signature = SIGNATURE.search(source)
    if signature:
        name = signature.group(1)
        for parameter in signature.group(2).split(","):
            words = parameter.replace("*", " ").split()
            if len(words) >= 2 and words[-1] != "scratch" and words[-2] in STORAGE and "*" in parameter:
                dtype = STORAGE[words[-2]]
                break
    row = {"kernel": name, "dtype": dtype}
    for field, names in FIELDS.items():
        row[field] = next((constants[n] for n in names if n in constants), "")
    row["constants"] = ";".join(f"{k}={v}" for k, v in sorted(constants.items()))
    return row


# "        /*29b0*/               @P0 LDG.E.U16 R126, desc[UR6][R126.64+0x60300] ;": address, operation, operands.
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
REGISTER = re.compile(r"\bR(\d+)\b")
COVER = 5
FP = ("FADD", "FMUL", "FFMA", "FMNMX", "FSEL", "FSETP")


def uncovered_loads(lines):
    """Global loads of the innermost loops with fewer than COVER FP instructions listed between the load and the
    first read of its value.

    A loop is the span of a backward branch, and an innermost one has no other inside it (a kernel's step loop; the
    loads that fill a window before it are not counted: there is nothing to do while they are on their way). A load
    is followed to the end of its loop: one whose value nothing reads by then (it is read at the top of the next
    pass) has the rest of the pass between, and is not counted.
    """
    code = [(int(m.group(1), 16), m.group(2), m.group(3)) for m in map(INSTRUCTION.match, lines) if m and m.group(2) != "NOP"]
    loops = []
    for address, op, operands in code:
        # A loop's branch back: BRA, or BRA.U on a predicate every thread of a warp has alike ("BRA.U !UP1, 0xb40").
        target = re.search(r"0x([0-9a-f]+)", operands) if op in ("BRA", "BRA.U") else None
        if target and int(target.group(1), 16) < address:
            loops.append((int(target.group(1), 16), address))
    loops = [span for span in loops if not any(other != span and span[0] <= other[0] and other[1] <= span[1] for other in loops)]
    fp_before = [0]
    for _, op, _ in code:
        fp_before.append(fp_before[-1] + op.startswith(FP))
    uncovered = 0
    for at, (address, op, operands) in enumerate(code):
        first = REGISTER.search(operands) if op.startswith("LDG") else None
        inside = [span for span in loops if span[0] <= address <= span[1]]
        if first is None or not inside:
            continue
        loop_end = min(inside, key=lambda span: span[1] - span[0])[1]
        # A 64- or 128-bit load fills the registers after its first.
        width = 4 if ".128" in op else 2 if ".64" in op else 1
        destinations = {str(int(first.group(1)) + i) for i in range(width)}
        for later in range(at + 1, len(code)):
            later_address, later_op, later_operands = code[later]
            if later_address > loop_end:
                break
            # Every operand but the first is read; a store and a compare read all of theirs.
            reads_all = later_op.startswith(("STG", "ISETP", "FSETP"))
            read = later_operands if reads_all else later_operands.partition(",")[2]
            if destinations.intersection(REGISTER.findall(read)):
                uncovered += fp_before[later] - fp_before[at + 1] < COVER
                break
    return uncovered


def occupancy(path):
    """The device's blocks of a kernel, from its .occupancy file (key=value lines); empty when there is none."""
    found = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            found[key.strip()] = value.strip()
    return {column: found.get(column, "") for column in OCCUPANCY + TRIM}


def label(row, stem):
    parts = [row["kernel"].replace("thor_direct_conv1d_", "") or stem.split(".")[0]]
    if row["dtype"]:
        parts.append(row["dtype"])
    for prefix, field, default in (("c", "channels", None), ("r", "taps", None), ("s", "stride", "1"), ("d", "dilation", "1")):
        if row[field] and row[field] != default:
            parts.append(prefix + row[field])
    parts.append(stem.split(".")[-1][:8])
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True, help="the directory THOR_DIRECT_CONV1D_KERNEL_DUMP named")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--filter", default="", help="substring of the labels to keep")
    args = parser.parse_args()
    if shutil.which("cuobjdump") is None:
        sys.exit("cuobjdump not found on PATH")
    cubins = sorted(args.dump.glob("*.cubin"))
    if not cubins:
        sys.exit(f"no *.cubin in {args.dump} (run with THOR_DIRECT_CONV1D_KERNEL_DUMP={args.dump})")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cubin in cubins:
        source_path = cubin.with_suffix(".cu")
        source = source_path.read_text() if source_path.exists() else ""
        described = describe(source)
        described.update(occupancy(cubin.with_suffix(".occupancy")))
        name = label(described, cubin.stem)
        if args.filter not in name:
            continue
        resources = parse_resources(run(["cuobjdump", "-res-usage", str(cubin)]))
        functions = parse_sass(run(["cuobjdump", "-sass", str(cubin)]))
        if not functions:
            sys.exit(f"no function in {cubin}")
        listing = []
        for function, lines in functions.items():
            listing += [f"// Function {function}"] + lines
            row = {"label": name, "function": function}
            row.update(described)
            row.update({k: resources.get(function, {}).get(k, "") for k in ("reg", "stack", "local", "shared")})
            counts = mix(lines)
            row["instructions"] = counts["instructions"]
            row.update({column: counts[column] for column in MIX})
            row["ldg_uncovered"] = uncovered_loads(lines)
            rows.append(row)
        (args.out / f"{name}.sass").write_text("\n".join(listing) + "\n")
        if source:
            (args.out / f"{name}.cu").write_text(source)

    if not rows:
        sys.exit(f"no kernel matching '{args.filter}' in {args.dump}")
    columns = (["label", "function", "kernel", "dtype"] + list(FIELDS) + ["reg", "stack", "local", "shared"] + list(OCCUPANCY) +
               list(TRIM) + ["instructions"] + list(MIX) + ["ldg_uncovered", "constants"])
    with open(args.out / SUMMARY, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"# {len(rows)} functions of {len(cubins)} kernels in {args.dump}; listings and {SUMMARY} in {args.out}")
    shown = (["label", "reg", "stack", "local", "shared", "blocks_per_sm", "model_blocks_per_sm", "trim_cap", "trim_registers",
              "trim_blocks_per_sm", "trim_local_bytes", "trim_kept", "trimmed_from_registers", "instructions"] + list(MIX) +
             ["ldg_uncovered"])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in shown}
    print("  ".join(c.ljust(widths[c]) if c == "label" else c.rjust(widths[c]) for c in shown))
    for r in sorted(rows, key=lambda r: r["label"]):
        # "-" for a field a kernel does not have (a trim's, without one): the table stays one of whole columns.
        print("  ".join((str(r[c]) or "-").ljust(widths[c]) if c == "label" else (str(r[c]) or "-").rjust(widths[c]) for c in shown))


if __name__ == "__main__":
    main()
