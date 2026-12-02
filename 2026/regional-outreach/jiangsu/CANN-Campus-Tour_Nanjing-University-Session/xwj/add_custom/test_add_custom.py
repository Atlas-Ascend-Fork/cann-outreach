import numpy as np
import pytest

try:
    import torch
    import torch_npu

    HAS_TORCH_NPU = True
except ImportError:
    HAS_TORCH_NPU = False


def reference_add(x, y):
    return (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)


def npu_add_custom(x, y):
    tx = torch.from_numpy(x).npu()
    ty = torch.from_numpy(y).npu()
    tz = torch.ops.npu.add_custom(tx, ty)
    return tz.cpu().numpy()


@pytest.mark.skipif(not HAS_TORCH_NPU, reason="torch_npu is not available")
@pytest.mark.parametrize("n2,n1", [(1, 16), (1, 17), (8, 128), (33, 257), (64, 512)])
def test_add_custom(n2, n1):
    rng = np.random.default_rng(0)
    x = rng.random((n2, n1), dtype=np.float32).astype(np.float16)
    y = rng.random((n2, n1), dtype=np.float32).astype(np.float16)

    expect = reference_add(x, y)
    result = npu_add_custom(x, y)

    assert result.shape == (n2, n1)
    assert result.dtype == np.float16
    np.testing.assert_allclose(result, expect, rtol=1e-2, atol=1e-2)