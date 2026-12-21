"""单算子和整网推理，共用同一个自定义算子。"""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch_npu

torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
call = ct.CDLL(str(Path(__file__).resolve().with_name('liblab.so'))).run_leaky
call.argtypes = [ct.c_void_p] * 4
call.restype = ct.c_int


class CustomLeaky(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('a', torch.tensor([0.1], dtype=torch.float32))

    def forward(self, x):
        assert x.shape == (8, 200, 1024) and x.dtype == torch.float32
        assert x.device.type == 'npu' and x.device == self.a.device
        x = x.contiguous()
        y = torch.empty_like(x)
        rc = call(x.data_ptr(), self.a.data_ptr(), y.data_ptr(),
                  torch.npu.current_stream().npu_stream)
        if rc:
            raise RuntimeError(f'LeakyReluCustom error {rc}')
        return y


@torch.no_grad()
def test():
    torch.manual_seed(2026)
    x = torch.from_numpy(np.fromfile('x.bin', np.float32).reshape(8, 200, 1024)).npu()
    op = CustomLeaky().npu()
    out = op(x)
    out.cpu().numpy().tofile('output.bin')
    torch.testing.assert_close(out.cpu(), nn.functional.leaky_relu(x.cpu(), 0.1))

    # 固定同一份权重，只替换中间的激活层。
    net = nn.Sequential(nn.Linear(1024, 1024), nn.LeakyReLU(0.1),
                        nn.Linear(1024, 10)).eval().npu()
    original = net(x).cpu()
    net[1] = op
    changed = net(x).cpu()
    print('network max_abs_error', (original - changed).abs().max().item())
    torch.testing.assert_close(changed, original, rtol=1e-4, atol=1e-4)
    print('PASS network', tuple(changed.shape))


if __name__ == '__main__':
    test()
