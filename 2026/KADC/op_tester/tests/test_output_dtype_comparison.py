import unittest
from unittest.mock import patch

import torch

from op_tester.runner import run_one
from op_tester.spec import OpSpec


class OutputDtypeComparisonTests(unittest.TestCase):
    def run_case(self, op_fn, golden_fn):
        spec = OpSpec(name="example", so="", dtype=torch.float32)
        with patch.object(torch.Tensor, "npu", lambda tensor: tensor, create=True):
            return run_one(spec, op_fn, golden_fn, [[1]], {}, "S1")

    def test_dtype_mismatch_is_not_hidden_by_lossy_golden_cast(self):
        result = self.run_case(
            lambda _: torch.tensor([1], dtype=torch.int64),
            lambda inputs, attrs: torch.tensor([1.9], dtype=torch.float32),
        )

        self.assertFalse(result.passed)
        self.assertEqual(result.msg, "dtype mismatch: npu=torch.int64 golden=torch.float32")

    def test_same_dtype_matching_outputs_pass(self):
        result = self.run_case(
            lambda _: torch.tensor([1.9], dtype=torch.float32),
            lambda inputs, attrs: torch.tensor([1.9], dtype=torch.float32),
        )

        self.assertTrue(result.passed, result.msg)
        self.assertEqual(result.max_diff, 0.0)

    def test_same_dtype_value_mismatch_still_fails(self):
        result = self.run_case(
            lambda _: torch.tensor([2.0], dtype=torch.float32),
            lambda inputs, attrs: torch.tensor([1.9], dtype=torch.float32),
        )

        self.assertFalse(result.passed)
        self.assertAlmostEqual(result.max_diff, 0.1, places=6)


if __name__ == "__main__":
    unittest.main()
