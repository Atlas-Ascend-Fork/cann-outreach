import ctypes as ct
from pathlib import Path

import torch
import torch_npu

SHAPE = (8, 200, 1024)
lib = ct.CDLL(str(Path(__file__).resolve().parent / 'build' / 'libbridge.so'))
lib.run_leaky.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
lib.run_leaky.restype = ct.c_int
registry = torch.library.Library('lab5', 'DEF')
registry.define('leaky_relu(Tensor x, float a) -> Tensor')


def leaky_npu(x, a):
    if x.device.type != 'npu' or x.dtype != torch.float32 or tuple(x.shape) != SHAPE:
        raise ValueError('Expected NPU float32 tensor with shape (8, 200, 1024)')
    if x.requires_grad or a == 0:
        raise ValueError('Inference only, nonzero slope required')
    with torch.npu.device(x.device):
        x = x.contiguous()
        y = torch.empty_like(x)
        stream = torch.npu.current_stream().npu_stream
        torch.npu.synchronize()
        rc = lib.run_leaky(x.data_ptr(), y.data_ptr(), a, stream)
        if rc:
            raise RuntimeError(f'LeakyReluCustom returned {rc}')
        return y


registry.impl('leaky_relu', leaky_npu, 'PrivateUse1')


@torch.inference_mode()
def check():
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    host = torch.randn(SHAPE, dtype=torch.float32)
    host[0, 0, :4] = torch.tensor([-10., -1., 0., 2.])
    x = host.to('npu:0')
    a = 0.1
    expected = torch.nn.functional.leaky_relu(x, negative_slope=a)
    actual = torch.ops.lab5.leaky_relu(x, a)
    print('device:', actual.device, 'samples:', actual[0, 0, :4].cpu().tolist())
    ref, out = expected.cpu(), actual.cpu()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out, torch.where(host < 0, host * a, host), rtol=1e-5, atol=1e-6)
    print('max_abs_error:', (out - ref).abs().max().item())
    print(f'[PASS] PyTorch LeakyReluCustom {out.numel()}/{out.numel()}')


if __name__ == '__main__':
    check()
