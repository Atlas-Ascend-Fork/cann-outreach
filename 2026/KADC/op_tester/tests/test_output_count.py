import unittest
from unittest.mock import patch

import torch

from op_tester.runner import run_one
from op_tester.spec import OpSpec


class DeclaredOutputCountTests(unittest.TestCase):
    def run_case(self, declared_count, npu_count, golden_count):
        spec = OpSpec(
            name="test",
            so="",
            num_inputs=1,
            num_outputs=declared_count,
            dtype=torch.float32,
        )

        def npu_op(x):
            outputs = tuple(x for _ in range(npu_count))
            return outputs[0] if npu_count == 1 else outputs

        def golden(inputs, attrs):
            outputs = tuple(inputs[0] for _ in range(golden_count))
            return outputs[0] if golden_count == 1 else outputs

        with patch.object(torch.Tensor, "npu", lambda tensor: tensor, create=True):
            return run_one(spec, npu_op, golden, [[2]], {}, "C1")

    def test_single_declared_output_passes(self):
        result = self.run_case(1, 1, 1)
        self.assertTrue(result.passed, result.msg)

    def test_two_declared_outputs_pass(self):
        result = self.run_case(2, 2, 2)
        self.assertTrue(result.passed, result.msg)

    def test_matching_single_outputs_cannot_satisfy_two_output_contract(self):
        result = self.run_case(2, 1, 1)
        self.assertFalse(
            result.passed, "unexpected PASS with one result for a two-output contract"
        )
        self.assertIn("expected=2 npu=1 golden=1", result.msg)

    def test_matching_extra_outputs_cannot_satisfy_two_output_contract(self):
        result = self.run_case(2, 3, 3)
        self.assertFalse(
            result.passed, "unexpected PASS with three results for a two-output contract"
        )
        self.assertIn("expected=2 npu=3 golden=3", result.msg)

    def test_npu_and_golden_count_mismatch_fails(self):
        result = self.run_case(2, 1, 2)
        self.assertFalse(result.passed, result.msg)
        self.assertIn("expected=2 npu=1 golden=2", result.msg)


if __name__ == "__main__":
    unittest.main()
