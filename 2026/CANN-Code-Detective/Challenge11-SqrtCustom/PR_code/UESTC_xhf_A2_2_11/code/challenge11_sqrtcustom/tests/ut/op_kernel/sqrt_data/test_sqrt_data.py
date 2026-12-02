"""Regression checks for reference data and explicit dtype handling (no NPU)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import compare_data
import gen_data


class SqrtDataTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.original_dir = compare_data.curr_dir
        compare_data.curr_dir = str(self.root)

    def tearDown(self):
        compare_data.curr_dir = self.original_dir
        self.directory.cleanup()

    def test_explicit_float16_overrides_unprefixed_filename(self):
        np.array([1, 2, 3], dtype=np.float16).tofile(self.root / 'case_golden.bin')
        np.array([1, 2, 4], dtype=np.float16).tofile(self.root / 'case_output.bin')
        self.assertFalse(compare_data.process('float16'))
        np.array([1, 2, 3], dtype=np.float16).tofile(self.root / 'case_output.bin')
        self.assertTrue(compare_data.process('float16'))

    def test_automatic_mode_supports_mixed_dtypes(self):
        for dtype in ('float16', 'float32'):
            values = np.array([0.0, 0.25, 4.0, 25.0], dtype=dtype)
            values.tofile(self.root / f'{dtype}_golden.bin')
            values.tofile(self.root / f'{dtype}_output.bin')
        self.assertTrue(compare_data.process())

    def test_generator_is_reproducible_and_not_identity(self):
        first = gen_data.generate(self.root)
        second = gen_data.generate(self.root)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(first >= 0))
        self.assertGreater(np.unique(first).size, 100)
        golden = np.fromfile(self.root / 'float32_golden_sqrt.bin', np.float32)
        np.testing.assert_array_equal(golden, np.sqrt(first.astype(np.float64)).astype(np.float32))
        self.assertFalse(np.allclose(first, golden))


if __name__ == '__main__':
    unittest.main()
