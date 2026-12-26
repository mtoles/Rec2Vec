from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from utils.downsample_tagged_training import sample_indices
from utils.sequence_tagged_benchmarks import process_identity, same_process


class TaggedBenchmarkSequenceTests(unittest.TestCase):
    def test_training_sample_is_fixed_unique_and_ten_percent(self):
        indices = sample_indices(8274, .1, 42)
        self.assertEqual(len(indices), 827)
        self.assertEqual(len(set(indices)), 827)
        self.assertTrue(np.all((indices >= 0) & (indices < 8274)))
        np.testing.assert_array_equal(indices, sample_indices(8274, .1, 42))

    def test_process_identity_detects_a_different_start_time(self):
        identity = process_identity(os.getpid())
        self.assertTrue(same_process(identity))
        identity['start_ticks'] += 1
        self.assertFalse(same_process(identity))

    def test_holding_parent_does_not_stop_its_child(self):
        with ExitStack() as cleanup:
            folder = Path(cleanup.enter_context(TemporaryDirectory()))
            ready, go, child_done, parent_done = [folder / name for name in ('ready', 'go', 'child_done', 'parent_done')]
            child_code = (f'from pathlib import Path; import time\n'
                          f'while not Path({str(go)!r}).exists(): time.sleep(.01)\n'
                          f'Path({str(child_done)!r}).write_text("done")\n')
            parent_code = (f'import subprocess,sys; from pathlib import Path\n'
                           f'child=subprocess.Popen([sys.executable,"-c",{child_code!r}])\n'
                           f'Path({str(ready)!r}).write_text(str(child.pid))\n'
                           f'child.wait()\nPath({str(parent_done)!r}).write_text("done")\n')
            parent = subprocess.Popen([sys.executable, '-c', parent_code])

            def release():
                go.touch()
                if parent.poll() is None:
                    os.kill(parent.pid, signal.SIGCONT)
                    parent.wait(timeout=5)

            cleanup.callback(release)
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            os.kill(parent.pid, signal.SIGSTOP)
            go.touch()
            deadline = time.monotonic() + 5
            while not child_done.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(child_done.exists())
            self.assertFalse(parent_done.exists())
            os.kill(parent.pid, signal.SIGCONT)
            self.assertEqual(parent.wait(timeout=5), 0)
            self.assertTrue(parent_done.exists())


if __name__ == '__main__':
    unittest.main()
