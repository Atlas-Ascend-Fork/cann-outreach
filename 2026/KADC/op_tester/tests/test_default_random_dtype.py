import unittest
from unittest.mock import patch

import torch

from op_tester.runner import run_tests
from op_tester.shape_gen import make_input_tensor
from op_tester.spec import OpSpec, ShapeGenConfig


class DefaultRandomDtypeTests(unittest.TestCase):
    def run_identity_case(self, dtype):
        spec = OpSpec(name="identity", so="", num_inputs=1, dtype=dtype)
        spec.shape_gen = ShapeGenConfig(
            ndim_min=1, ndim_max=1, dim_min=4, dim_max=4, num_cases=1
        )
        with patch.object(torch.Tensor, "npu", lambda tensor: tensor, create=True):
            return run_tests(
                spec,
                ".",
                num_cases=1,
                verbose=False,
                load_so=False,
                op_fn=lambda tensor: tensor,
                golden_fn=lambda inputs, attrs: inputs[0],
            )

    def test_default_random_input_supports_declared_integer_dtypes(self):
        integer_dtypes = (
            torch.int64,
            torch.int32,
            torch.int16,
            torch.int8,
            torch.uint8,
            torch.bool,
        )
        for dtype in integer_dtypes:
            with self.subTest(dtype=dtype):
                result = self.run_identity_case(dtype)
                self.assertEqual(len(result), 1)
                self.assertTrue(result[0].passed, result[0].msg)

    def test_default_random_input_still_supports_float_dtype(self):
        result = self.run_identity_case(torch.float32)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].passed, result[0].msg)

    def test_default_random_uint8_input_stays_in_unsigned_range(self):
        rng = torch.Generator().manual_seed(7)
        tensor = make_input_tensor([256], torch.uint8, "random", rng)
        self.assertGreaterEqual(int(tensor.min()), 0)
        self.assertLessEqual(int(tensor.max()), 100)


if __name__ == "__main__":
    unittest.main()
