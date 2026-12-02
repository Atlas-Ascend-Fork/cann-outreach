import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import compare_data


class CompareDataTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.previous_directory = compare_data.curr_dir
        compare_data.curr_dir = self.directory.name
        self.golden = Path(self.directory.name) / 'float32_golden_abs.bin'
        self.output = Path(self.directory.name) / 'float32_output_abs_0.bin'

    def tearDown(self):
        compare_data.curr_dir = self.previous_directory
        self.directory.cleanup()

    def compare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return compare_data.process('float32')

    def write_pair(self, golden, output):
        np.asarray(golden, dtype=np.float32).tofile(self.golden)
        np.asarray(output, dtype=np.float32).tofile(self.output)

    def test_missing_both_files(self):
        self.assertFalse(self.compare())

    def test_missing_output(self):
        np.array([1], dtype=np.float32).tofile(self.golden)
        self.assertFalse(self.compare())

    def test_missing_golden(self):
        np.array([1], dtype=np.float32).tofile(self.output)
        self.assertFalse(self.compare())

    def test_empty_buffers(self):
        self.write_pair([], [])
        self.assertFalse(self.compare())

    def test_truncated_output(self):
        self.write_pair([1, 2, 3], [1, 2])
        self.assertFalse(self.compare())

    def test_abs_with_infinity(self):
        values = np.array([-8, -1.5, -0.0, 0, 2.5, -np.inf, np.inf], dtype=np.float32)
        self.write_pair(np.abs(values), np.abs(values))
        self.assertTrue(self.compare())

    def test_identity_is_rejected(self):
        self.write_pair([8, 1.5, 0, 2.5], [-8, -1.5, -0.0, 2.5])
        self.assertFalse(self.compare())

    def test_negative_zero_is_rejected(self):
        self.write_pair([0.0], [-0.0])
        self.assertFalse(self.compare())

    def test_negative_infinity_is_rejected(self):
        self.write_pair([np.inf], [-np.inf])
        self.assertFalse(self.compare())

    def test_unexpected_nan_is_rejected(self):
        self.write_pair([1.0], [np.nan])
        self.assertFalse(self.compare())


if __name__ == '__main__':
    unittest.main()
