import numpy as np
import torch

def test_relu():
    np.random.seed(1)
    shape = [4, 3, 2, 11]
    x_np = np.random.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    torch_x = torch.from_numpy(x_np)
    golden = torch.relu(torch_x).numpy()
    print("输入shape：", x_np.shape)
    print("Torch Golden结果：")
    print(golden)
    print("验证脚本就绪，可用于算子输出比对")

if __name__ == "__main__":
    test_relu()