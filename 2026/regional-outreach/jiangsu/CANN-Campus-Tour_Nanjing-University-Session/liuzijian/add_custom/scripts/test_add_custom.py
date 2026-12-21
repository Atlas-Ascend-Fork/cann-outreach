import numpy as np
import torch
import torch_npu


def run_add_custom(x, y):
    z = torch.ops.add_custom.add_custom(x, y)
    return z


def test_add_custom_basic():
    n2, n1 = 4, 4
    x = torch.randn(n2, n1, dtype=torch.float16).npu()
    y = torch.randn(n2, n1, dtype=torch.float16).npu()
    z = run_add_custom(x, y)
    expected = (x + y).cpu().numpy()
    actual = z.cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
    print("test_add_custom_basic: PASS")


def test_add_custom_shape():
    n2, n1 = 8, 16
    x = torch.randn(n2, n1, dtype=torch.float16).npu()
    y = torch.randn(n2, n1, dtype=torch.float16).npu()
    z = run_add_custom(x, y)
    assert z.shape == (n2, n1), f"Expected shape ({n2}, {n1}), got {tuple(z.shape)}"
    print("test_add_custom_shape: PASS")


if __name__ == "__main__":
    test_add_custom_basic()
    test_add_custom_shape()