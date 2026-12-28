"""Tests of nsys_gate_gaps.py on a small synthetic nsys SQLite export."""
import os
import sqlite3
import tempfile
import unittest

import nsys_gate_gaps as gate_gaps

US = 1000  # ns


def capture(kernels, copies, calls):
    """kernels (start, end, stream, name, correlation), copies (start, end, stream, bytes, correlation), runtime calls
    (start, end, name, correlation), times in us."""
    handle = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
    handle.close()
    db = sqlite3.connect(handle.name)
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT, demangledName INT, correlationId INT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT, bytes INT, copyKind INT, correlationId INT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, globalTid INT, nameId INT, correlationId INT)")
    names = {}

    def name_id(name):
        if name not in names:
            names[name] = len(names) + 1
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (names[name], name))
        return names[name]

    for start, end, stream, name, corr in kernels:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (start * US, end * US, stream, name_id(name), corr))
    for start, end, stream, size, corr in copies:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, 2, ?)", (start * US, end * US, stream, size, corr))
    for start, end, name, corr in calls:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, 7, ?, ?)", (start * US, end * US, name_id(name), corr))
    db.commit()
    db.close()
    return handle.name


# The gate runs 0 to 100. The host enqueued the first batch's kernel late, at 250 (after the gate opened), and the second
# batch's before the gate ended; the batches run 260 to 290; the host waits from 120 and returns at 295.
KERNELS = [(0, 100, 0, "smallNetworkGateKernel", 1), (260, 270, 5, "loss", 3), (275, 285, 5, "loss", 4)]
COPIES = [(285, 290, 6, 4, 5)]
CALLS = [
    (-50, -48, "cudaLaunchKernel_v7000", 1),
    (-40, -39, "cudaEventRecord_v3020", 2),
    (250, 252, "cudaLaunchKernel_v7000", 3),
    (60, 61, "cuLaunchKernel", 4),
    (62, 63, "cudaMemcpyAsync_v3020", 5),
    (120, 295, "cudaEventSynchronize_v3020", 6),
]


class GateGapsTest(unittest.TestCase):
    def setUp(self):
        self.path = capture(KERNELS, COPIES, CALLS)

    def tearDown(self):
        os.unlink(self.path)

    def test_the_head_span_and_wait(self):
        g = gate_gaps.gaps(*gate_gaps.load(self.path))
        self.assertEqual(g["head"], 160 * US)
        self.assertEqual(g["span"], 30 * US)
        self.assertEqual(g["wait"].end - g["last_end"], 5 * US)
        self.assertEqual(g["gate_call"].start, -50 * US)

    def test_a_launch_enqueued_after_the_gate_opened_is_listed(self):
        g = gate_gaps.gaps(*gate_gaps.load(self.path))
        self.assertEqual([c.name for c in g["enqueued_after"]], ["cudaLaunchKernel"])
        self.assertEqual(g["enqueues_before"], 4)  # the gate's launch, the start event, the second kernel and the copy

    def test_the_report_names_the_late_launch(self):
        text = gate_gaps.report(self.path, 2, 40)
        self.assertIn("first work   +160.0", text)  # 260, from the gate's end at 100
        self.assertIn("enqueued at +150.0", text)  # the late launch, at 250

    def test_no_gate_is_an_error(self):
        path = capture([(0, 10, 5, "loss", 1)], [], [])
        try:
            with self.assertRaises(ValueError):
                gate_gaps.gaps(*gate_gaps.load(path))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
