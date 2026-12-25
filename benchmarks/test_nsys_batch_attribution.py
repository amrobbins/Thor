"""Tests of nsys_batch_attribution.py on a small synthetic nsys SQLite export."""
import contextlib
import io
import os
import sqlite3
import tempfile
import unittest

import nsys_batch_attribution as attribution

US = 1000  # ns


def capture(kernels, copies=(), marks=(), ranges=()):
    """An export with the tables the scripts read: kernels (start, end, stream, name), copies (start, end, stream,
    bytes), NVTX marks (at, text) and ranges (start, end, text), times in us."""
    handle = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
    handle.close()
    db = sqlite3.connect(handle.name)
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT, demangledName INT, gridX INT, "
               "gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT, bytes INT, copyKind INT)")
    db.execute("CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, text TEXT, textId INT)")
    names = {}
    for start, end, stream, name in kernels:
        if name not in names:
            names[name] = len(names) + 1
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (names[name], name))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, 4, 1, 1, 256, 1, 1)",
                   (start * US, end * US, stream, names[name]))
    for start, end, stream, size in copies:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, 8)", (start * US, end * US, stream, size))
    for at, text in marks:
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?, NULL, 34, ?, NULL)", (at * US, text))
    for i, (start, end, text) in enumerate(ranges):
        # One range's text through StringIds, as nsys may store it.
        if i == 0:
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (1000, text))
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, NULL, 1000)", (start * US, end * US))
        else:
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, NULL)", (start * US, end * US, text))
    db.commit()
    db.close()
    return handle.name


# Two gated batches after the gate, then the plans alone.
#   batch:   gemm 10 us (stream 1); sum 5 (stream 1, no plan runs it); norm 4 on stream 2, 2 of them beside the gemm;
#            the input's copy 1; idle 3 between the batches.
#   alone:   "0.ffn_up fwd x2": gemm 8 twice, 1 apart; "1.ffn_norm bwd x1": norm 4 and stage 3 (which the batch does not
#            run: its fused group's kernel "sum" took its place, say).
KERNELS = [
    (0, 100, 0, "smallNetworkGateKernel"),
    (100, 110, 1, "gemm"), (108, 112, 2, "norm"), (112, 117, 1, "sum"),
    (121, 131, 1, "gemm"), (129, 133, 2, "norm"), (133, 138, 1, "sum"),
    (200, 208, 1, "gemm"), (209, 217, 1, "gemm"),
    (300, 304, 2, "norm"), (305, 308, 2, "stage"),
]
COPIES = [(117, 118, 1, 4096), (138, 139, 1, 4096)]
MARKS = [(150, "gated batches 2")]
RANGES = [(190, 220, "alone 0.ffn_up fwd x2"), (290, 310, "alone 1.ffn_norm bwd x1")]


class AttributionTest(unittest.TestCase):
    def setUp(self):
        self.path = capture(KERNELS, COPIES, MARKS, RANGES)

    def tearDown(self):
        os.unlink(self.path)

    def parts(self):
        ranges, batches = attribution.nvtx(self.path)
        self.assertEqual(batches, 2)
        self.assertEqual([r.layer for r in ranges], ["ffn_up fwd", "ffn_norm bwd"])
        return attribution.attribute(attribution.load(self.path), ranges, batches)

    def test_the_parts_add_up_to_other(self):
        p = {k: v / US for k, v in self.parts()["parts"].items()}
        self.assertAlmostEqual(p["span"], 19.5)  # 100 to 139 over two batches
        self.assertAlmostEqual(p["plans alone"], 8.5 + 8.0)  # 17 us span over 2 runs; 8 us of one run
        self.assertAlmostEqual(p["other"], 19.5 - 16.5)
        self.assertAlmostEqual(p["work no plan does"], 5.0 + 1.0)  # the sum and the copy
        self.assertAlmostEqual(p["the plans' kernels in the batch, less alone"], 2.0)  # the gemm 10 against 8
        self.assertAlmostEqual(p["plan work not in the batch"], -3.0)  # the stage
        self.assertAlmostEqual(p["idle"], 1.5)  # 3 us between the batches, over two
        self.assertAlmostEqual(p["overlap"], -2.0)  # the norm beside the gemm
        self.assertAlmostEqual(p["gaps alone"], -0.5 - 1.0)  # 1 us between the gemms, over 2 runs; 1 us in the norm's
        parts = ["work no plan does", "the plans' kernels in the batch, less alone", "plan work not in the batch", "idle",
                 "overlap", "gaps alone"]
        self.assertAlmostEqual(sum(p[k] for k in parts), p["other"])

    def test_the_tallies_name_the_work_and_its_layers(self):
        result = self.parts()
        self.assertEqual(set(result["extra"]), {"sum", "[copy DtoD] 4096 bytes"})
        self.assertAlmostEqual(result["extra"]["sum"].launches, 1.0)
        self.assertEqual(set(result["missing"]), {"stage"})
        self.assertEqual(result["missing"]["stage"].layers, {"ffn_norm bwd"})
        tally, batch_ns, alone_ns = result["slower"]["gemm"]
        self.assertEqual(tally.layers, {"ffn_up fwd"})
        self.assertAlmostEqual((batch_ns - alone_ns) / US, 2.0)
        self.assertAlmostEqual((result["slower"]["norm"][1] - result["slower"]["norm"][2]) / US, 0.0)

    def test_extra_launches_of_a_plans_kernel_are_work_no_plan_does(self):
        # A third gemm a batch: the plans launch one, so one is past them.
        path = capture(KERNELS + [(113, 115, 3, "gemm"), (134, 136, 3, "gemm")], COPIES, MARKS, RANGES)
        try:
            ranges, batches = attribution.nvtx(path)
            result = attribution.attribute(attribution.load(path), ranges, batches)
            extra = result["extra"]["gemm"]
            self.assertAlmostEqual(extra.launches, 1.0)
            self.assertAlmostEqual(extra.ns / US, 6.0)  # half of the 12 us a batch the two gemms take
            p = result["parts"]
            parts = ["work no plan does", "the plans' kernels in the batch, less alone", "plan work not in the batch",
                     "idle", "overlap", "gaps alone"]
            self.assertAlmostEqual(sum(p[k] for k in parts), p["other"])
        finally:
            os.unlink(path)

    def test_main_prints_the_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(attribution.main([self.path, "--top", "5"]), 0)
        text = out.getvalue()
        self.assertIn("2 batches, 2 plans alone", text)
        self.assertIn("work no plan does", text)
        self.assertIn("[ffn_norm bwd]", text)

    def test_nsys_gpu_batch_stops_at_the_alone_runs(self):
        import nsys_gpu_batch

        work = nsys_gpu_batch.before_alone_runs(self.path, nsys_gpu_batch.after_last_gate(nsys_gpu_batch.load(self.path)))
        self.assertEqual(max(w.end for w in work), 139 * US)
        self.assertEqual(len(work), 8)

    def test_a_capture_without_ranges_is_refused(self):
        path = capture(KERNELS[:7], COPIES, MARKS)
        try:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(attribution.main([path]), 1)
            self.assertIn("--attribute", err.getvalue())
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
