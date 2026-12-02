#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-independent self-test for the gcd123 golden logic and data pipeline.

Run with:
    python3 scripts/test_gcd123.py

These tests do not require an NPU or a compiled operator package. They check
that the broadcast rules, GCD semantics and generated binary data are
consistent with what the AscendC kernel implements.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

from golden import broadcast_shape, gcd_int, golden
from gen_data import gen_case


class Gcd123GoldenTest(unittest.TestCase):

    def test_broadcast_shape(self):
        self.assertEqual(broadcast_shape([4, 3, 2, 2], [4, 3, 2, 2]),
                         [4, 3, 2, 2])
        self.assertEqual(broadcast_shape([4, 3, 2, 2], [1, 1, 1, 1]),
                         [4, 3, 2, 2])
        self.assertEqual(broadcast_shape([1, 3, 4, 1], [2, 1, 4, 8]),
                         [2, 3, 4, 8])
        with self.assertRaises(ValueError):
            broadcast_shape([2, 3, 4, 5], [2, 3, 4, 6])
        with self.assertRaises(ValueError):
            broadcast_shape([3, 4, 5], [3, 4, 5])

    def test_gcd_int(self):
        self.assertEqual(gcd_int(0, 0), 0)
        self.assertEqual(gcd_int(0, 12), 12)
        self.assertEqual(gcd_int(12, 0), 12)
        self.assertEqual(gcd_int(48, 18), 6)
        self.assertEqual(gcd_int(-48, 18), 6)

    def test_golden_values(self):
        a = np.array([[[[0, 12, 48, 18]]]], dtype=np.float16)
        b = np.array([[[[0, 8, 18, 30]]]], dtype=np.float16)
        out = golden(a, b)
        self.assertEqual(out.shape, (1, 1, 1, 4))
        np.testing.assert_array_equal(
            out.astype(np.float32), np.array([0, 4, 6, 6], dtype=np.float32)
        )

    def test_generated_binaries(self):
        with tempfile.TemporaryDirectory() as d:
            gen_case([2, 1, 4, 1], [1, 3, 1, 8], d, seed=7)
            self_arr = np.fromfile(os.path.join(d, "self.bin"), dtype=np.float16)
            other_arr = np.fromfile(os.path.join(d, "other.bin"), dtype=np.float16)
            golden_arr = np.fromfile(os.path.join(d, "golden.bin"),
                                     dtype=np.float16)
            self.assertEqual(self_arr.size, 8)
            self.assertEqual(other_arr.size, 24)
            self.assertEqual(golden_arr.size, 2 * 3 * 4 * 8)
            np.testing.assert_array_equal(
                golden_arr,
                golden(self_arr.reshape(2, 1, 4, 1),
                       other_arr.reshape(1, 3, 1, 8)).reshape(-1)
            )


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
