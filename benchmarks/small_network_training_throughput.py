"""Training batches a second through the real Trainer on a very small network, and what each piece of the Trainer
costs at that rate.

Meant to be read against thor_small_network_step_benchmark (benchmarks/SmallNetworkStepBenchmark.cpp), which drives the
same network's stamp directly: there the host submit cost and the GPU's own time per batch are measured with no data
loader, no submit coordinator thread, no completion callbacks and no stats. The gap between that benchmark's
"pipelined" rate and the base rate here is what the Trainer adds; the variants here say which part of it.

Network (the same as the C++ benchmark): NetworkInput "features" [16] -> --hidden FullyConnected layers of --width
(default activation) -> FullyConnected [1] no activation -> MSE (FP32) -> NetworkOutput "loss". In-memory NumPy
dataset, not shuffled. SGD with momentum 0.9 (or --optimizer adam).

Variants (--variants, default all of these):
  base      device_storage="off", loss reported every batch, submit coordinator on, max_in_flight_batches=4
  device    as base, device_storage="best_effort" (the dataset lives on the GPU; batches load device to device)
  noloss    as base, scalar_tensors_to_report=[] (the completion callback reads no loss)
  nocoord   as base, THOR_TRAINING_GPU_SUBMIT_COORDINATOR=0 (submits on the scheduler thread, no hand-off; since
            1769 a run alone on its GPU submits on its scheduler thread anyway, so this should match base)
  depth2    as base, max_in_flight_batches=2
  depth8    as base, max_in_flight_batches=8
  depth16   as base, max_in_flight_batches=16
  lean      device + noloss + nocoord together

Reported: the Trainer's own train-phase rate (final_training_stats.batches_per_second: EMA over completion-callback
timestamps, inactive gaps between epochs excluded), and the fit's wall time with its startup. Each case runs --repeats
times (default 3): the median rate is reported, with the lowest and highest.

Usage: python3 benchmarks/small_network_training_throughput.py [--batch 1,32,256,1024] [--hidden 0,2] [--width 32]
       [--optimizer sgd|adam] [--batches-per-fit 10000] [--repeats 3] [--variants base,device,...] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import thor

IN_FEATURES = 16
OUT_FEATURES = 1
MAX_ROWS = 1 << 19

VARIANTS = {
    "base": dict(device_storage="off", report_loss=True, coordinator=True, depth=4),
    "device": dict(device_storage="best_effort", report_loss=True, coordinator=True, depth=4),
    "noloss": dict(device_storage="off", report_loss=False, coordinator=True, depth=4),
    "nocoord": dict(device_storage="off", report_loss=True, coordinator=False, depth=4),
    "depth2": dict(device_storage="off", report_loss=True, coordinator=True, depth=2),
    "depth8": dict(device_storage="off", report_loss=True, coordinator=True, depth=8),
    "depth16": dict(device_storage="off", report_loss=True, coordinator=True, depth=16),
    "lean": dict(device_storage="best_effort", report_loss=False, coordinator=False, depth=4),
}


def _uints(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


def _network(name: str, hidden: int, width: int) -> thor.Network:
    n = thor.Network(name)
    features = thor.layers.NetworkInput(n, "features", [IN_FEATURES], thor.DataType.fp32)
    labels = thor.layers.NetworkInput(n, "labels", [OUT_FEATURES], thor.DataType.fp32)
    x = features.get_feature_output()
    for _ in range(hidden):
        x = thor.layers.FullyConnected(n, x, width, True).get_feature_output()
    predictions = thor.layers.FullyConnected(n, x, OUT_FEATURES, True, activation=None).get_feature_output()
    loss = thor.losses.MSE(n, predictions, labels.get_feature_output(), thor.DataType.fp32)
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), thor.DataType.fp32)
    return n


def _data(batch: int, rows: int, device_storage: str) -> thor.data.TrainingData:
    rng = np.random.default_rng(1766)
    validate_rows = batch
    x = rng.standard_normal((rows + validate_rows, IN_FEATURES)).astype(np.float32)
    y = (x[:, :1] * 0.5 - x[:, 1:2] + 0.25).astype(np.float32)
    dataset = thor.data.NumpyDataset({"features": x, "labels": y})
    splits = thor.data.DatasetSplitManifest(
        dataset=dataset,
        train_indices=np.arange(rows, dtype=np.int64),
        validate_indices=np.arange(rows, rows + validate_rows, dtype=np.int64),
    )
    policy = thor.data.BatchPolicy(batch_size=batch, randomize_train=False)
    return thor.data.TrainingData(
        dataset=dataset,
        splits=splits,
        batching=policy,
        dataset_name="small_network_throughput",
        device_storage=device_storage,
    )


def _optimizer(kind: str):
    if kind == "adam":
        return thor.optimizers.Adam(alpha=1.0e-3)
    return thor.optimizers.Sgd(initial_learning_rate=1.0e-3, momentum=0.9)


def run_case(batch: int, hidden: int, width: int, optimizer: str, batches_per_fit: int, variant: str) -> dict:
    settings = VARIANTS[variant]
    rows = min(MAX_ROWS, batch * batches_per_fit)
    rows -= rows % batch
    batches_per_epoch = rows // batch
    # At least two epochs, so the reported rate is not only the first epoch's.
    epochs = max(2, math.ceil(batches_per_fit / batches_per_epoch))

    previous = os.environ.get("THOR_TRAINING_GPU_SUBMIT_COORDINATOR")
    if settings["coordinator"]:
        os.environ.pop("THOR_TRAINING_GPU_SUBMIT_COORDINATOR", None)
    else:
        os.environ["THOR_TRAINING_GPU_SUBMIT_COORDINATOR"] = "0"
    try:
        network = _network(f"small_net_{variant}_{hidden}x{width}_b{batch}", hidden, width)
        trainer = thor.training.Trainer(
            network,
            data=_data(batch, rows, settings["device_storage"]),
            optimizer=_optimizer(optimizer),
            stats_interval_s=3600.0,
            stats_color="never",
            max_in_flight_batches=settings["depth"],
            scalar_tensors_to_report=["loss"] if settings["report_loss"] else [],
        )
        started = time.perf_counter()
        result = trainer.fit(epochs=epochs)
        wall = time.perf_counter() - started
    finally:
        if previous is None:
            os.environ.pop("THOR_TRAINING_GPU_SUBMIT_COORDINATOR", None)
        else:
            os.environ["THOR_TRAINING_GPU_SUBMIT_COORDINATOR"] = previous

    row = dict(
        variant=variant,
        optimizer=optimizer,
        hidden=hidden,
        width=width,
        batch=batch,
        epochs=epochs,
        batches_per_epoch=batches_per_epoch,
        status=result.status,
        fit_wall_s=wall,
        batches_per_s=None,
        samples_per_s=None,
        device_storage_used=None,
        error=result.exception_message if result.failed() else "",
    )
    stats = result.final_training_stats
    if stats is not None:
        row["batches_per_s"] = stats.batches_per_second
        row["samples_per_s"] = stats.samples_per_second
        report = getattr(stats, "device_dataset_storage", None)
        if report is not None:
            row["device_storage_used"] = getattr(report, "used", None)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch", type=_uints, default=[1, 32, 256, 1024])
    parser.add_argument("--hidden", type=_uints, default=[0, 2])
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--batches-per-fit", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--csv", default="")
    args = parser.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    for v in variants:
        if v not in VARIANTS:
            parser.error(f"unknown variant {v!r}; known: {', '.join(VARIANTS)}")

    rows = []
    print(f"{'variant':8} {'hidden':>7} {'batch':>6} {'epochs':>6} {'batches/s':>10} {'vs base':>8} "
          f"{'lowest':>8} {'highest':>8} {'fit_s':>7}  note")
    for hidden in args.hidden:
        for batch in args.batch:
            base_rate = None
            for variant in variants:
                runs = []
                for _ in range(max(1, args.repeats)):
                    try:
                        runs.append(run_case(batch, hidden, args.width, args.optimizer, args.batches_per_fit, variant))
                    except Exception as e:  # report and keep going: one variant failing should not end the sweep
                        runs.append(dict(variant=variant, optimizer=args.optimizer, hidden=hidden, width=args.width,
                                         batch=batch, epochs=0, batches_per_epoch=0, status="error", fit_wall_s=0.0,
                                         batches_per_s=None, samples_per_s=None, device_storage_used=None,
                                         error=f"{type(e).__name__}: {e}"))
                rated = sorted((r for r in runs if r["batches_per_s"]), key=lambda r: r["batches_per_s"])
                row = dict(rated[len(rated) // 2]) if rated else dict(runs[0])
                row["repeats"] = len(runs)
                row["min_batches_per_s"] = rated[0]["batches_per_s"] if rated else None
                row["max_batches_per_s"] = rated[-1]["batches_per_s"] if rated else None
                if len(rated) < len(runs) and not row["error"]:
                    row["error"] = next(r["error"] for r in runs if not r["batches_per_s"])
                rows.append(row)
                rate = row["batches_per_s"]
                if variant == "base" and rate:
                    base_rate = rate
                ratio = f"{rate / base_rate:7.2f}x" if (rate and base_rate) else f"{'':8}"
                note = row["error"] or ""
                if row["device_storage_used"] is False and VARIANTS[variant]["device_storage"] != "off":
                    note = (note + " device storage NOT used").strip()
                rate_text = f"{rate:10.0f}" if rate else f"{'n/a':>10}"
                low = f"{row['min_batches_per_s']:8.0f}" if row["min_batches_per_s"] else f"{'n/a':>8}"
                high = f"{row['max_batches_per_s']:8.0f}" if row["max_batches_per_s"] else f"{'n/a':>8}"
                print(f"{variant:8} {str(hidden) + 'x' + str(args.width):>7} {batch:6d} {row['epochs']:6d} "
                      f"{rate_text} {ratio} {low} {high} {row['fit_wall_s']:7.1f}  {note}")
                sys.stdout.flush()

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
