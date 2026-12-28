"""Tests of nsys_gpu_batch.py --every-gate on a small synthetic nsys SQLite export."""
import os
import sqlite3
import tempfile
import unittest

import nsys_gpu_batch as gpu_batch

US = 1000  # ns


def capture(kernels, copies):
    """kernels (start, end, stream, name, grid), copies (start, end, stream, bytes), times in us."""
    handle = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
    handle.close()
    db = sqlite3.connect(handle.name)
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT, demangledName INT, gridX INT, gridY INT, "
               "gridZ INT, blockX INT, blockY INT, blockZ INT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT, bytes INT, copyKind INT)")
    names = {}
    for start, end, stream, name, grid in kernels:
        if name not in names:
            names[name] = len(names) + 1
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (names[name], name))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, 1, 1, 256, 1, 1)", (start * US, end * US, stream, names[name], grid))
    for start, end, stream, size in copies:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, 2)", (start * US, end * US, stream, size))
    db.commit()
    db.close()
    return handle.name


GATE = "smallNetworkGateKernel"
# Two cases of two batches each. The first: warm-up work before its gate (not its run's), then loss kernels of 10 us back to
# back with a copy beside the second. The second, placed 5 ms later: its contest's kernel and warm-up before its gate, then
# loss kernels of 10 us with 8 us idle between them, and work 2 ms after them that is the next thing's.
KERNELS = [
    (-300, -290, 5, "loss", 4096),
    (0, 100, 0, GATE, 1),
    (104, 114, 5, "loss", 4096),
    (114, 124, 5, "loss", 4096),
    (5000, 5040, 5, "contest", 512),
    (5100, 5110, 5, "loss", 4096),
    (6000, 6100, 0, GATE, 1),
    (6103, 6113, 5, "loss", 4096),
    (6121, 6131, 5, "loss", 4096),
    (8200, 8210, 5, "later", 1),
]
COPIES = [(116, 118, 6, 4)]


class EveryGateTest(unittest.TestCase):
    def setUp(self):
        self.path = capture(KERNELS, COPIES)

    def tearDown(self):
        os.unlink(self.path)

    def test_each_gates_run_is_its_batches_alone(self):
        runs = gpu_batch.gated_runs(gpu_batch.load(self.path))
        self.assertEqual([len(run) for run in runs], [3, 2])
        self.assertEqual([w.name for w in runs[0]], ["loss", "loss", "[copy DtoH]"])
        self.assertEqual({w.name for w in runs[1]}, {"loss"})

    def test_a_run_that_waits_between_its_kernels_shows_as_idle_not_as_longer_kernels(self):
        runs = gpu_batch.gated_runs(gpu_batch.load(self.path))
        fast = gpu_batch.gate_line(1, runs[0], 2, 90)
        slow = gpu_batch.gate_line(2, runs[1], 2, 90)
        self.assertIn("per batch    10.0 us, GPU busy    10.0, idle    0.0", fast)
        self.assertIn("per batch    14.0 us, GPU busy    10.0, idle    4.0", slow)
        for line in (fast, slow):
            self.assertIn("longest   10.00 us each  loss  grid 4096 block 256", line)

    def test_a_gate_with_nothing_after_it_says_so(self):
        self.assertIn("nothing ran", gpu_batch.gate_line(3, [], 16, 90))

    def test_main_prints_a_line_a_gate(self):
        self.assertEqual(gpu_batch.main([self.path, "--every-gate", "--batches", "2"]), 0)


if __name__ == "__main__":
    unittest.main()
