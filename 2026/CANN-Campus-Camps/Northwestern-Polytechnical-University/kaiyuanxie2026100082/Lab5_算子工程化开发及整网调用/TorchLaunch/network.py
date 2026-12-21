import torch
from torch import nn
import verify  # 加载 libbridge.so 并注册 lab5::leaky_relu


class CustomLeakyReLU(nn.Module):
    def __init__(self, slope):
        super().__init__()
        self.slope = slope
        self.calls = 0

    def forward(self, x):
        y = torch.ops.lab5.leaky_relu(x, self.slope)
        self.calls += 1
        return y


class SequenceClassifier(nn.Module):
    # 8 个样本，每个样本 200 个位置，每个位置 64 个特征。
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 1024)
        self.activation = nn.LeakyReLU(negative_slope=0.1)
        self.head = nn.Linear(1024, 10)

    def forward(self, x):
        hidden = self.activation(self.proj(x))  # [8, 200, 1024]
        return self.head(hidden.mean(dim=1))  # [8, 10]


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    model = SequenceClassifier().eval().to('npu:0')
    samples = torch.randn(8, 200, 64).to('npu:0')
    baseline = model(samples).cpu()

    # 复用同一个网络及输入，仅替换激活层，比较两次推理的分类分数。
    model.activation = CustomLeakyReLU(model.activation.negative_slope).eval()
    actual = model(samples).cpu()
    if model.activation.calls != 1 or actual.shape != (8, 10):
        raise RuntimeError('Unexpected custom operator call count or output shape')
    if not torch.isfinite(actual).all() or not torch.isfinite(baseline).all():
        raise RuntimeError('Non-finite logits')
    diff = (actual - baseline).abs()
    matches = (actual.argmax(1) == baseline.argmax(1)).sum().item()
    print('device:', samples.device, 'custom calls:', model.activation.calls)
    print('logits:', tuple(actual.shape), 'max_abs_error:', diff.max().item())
    print('top1 agreement:', matches, '/ 8')
    torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-6)
    if matches != 8:
        raise RuntimeError('Predicted classes differ')
    print('[PASS] Lab5 Network 80/80 logits, 8/8 predictions')


if __name__ == '__main__':
    main()
