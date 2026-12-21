# Lab4 · Sinh 向量算子（使用 TBuf）

用 Ascend C 实现逐元素计算 `sinh(x) = (exp(x) - exp(-x)) / 2`。输入和输出均为 16,384 个 float32 元素。

## 实现思路

8 个核各处理 2,048 个元素。每核分 16 轮，每轮处理 128 个元素，依次完成数据搬入、向量计算和结果搬出。输入、输出队列均使用双缓冲。

在 VECCALC 区域为每个核分配一个 TBuf，大小为 128 × 4 = 512 字节，各轮复用。输出张量保存 exp(x)，TBuf 先保存 -x，再原地计算 exp(-x)。两项相减后乘 0.5，输入张量保持不变。

对应的另一种实现见 [不使用 TBuf](../Sinh/README.md)。两个版本使用相同的测试数据和误差标准。

## 在 HiLab 复现

实测环境为 openEuler 24.03（aarch64）、Ascend 910B3、CANN 9.2.2、CMake 3.31.12 和 Python 3.12。运行前确认 CANN 环境已加载，`ASCEND_HOME_PATH` 指向工具包目录，Python 可导入 NumPy。

```bash
cd /workspace/GitCode/Lab4_向量编程进阶算子/SinhTBuf
bash run.sh
```

`run.sh` 每次创建独立的 `build_run.*` 目录，依次生成数据、编译并运行。

- `scripts/gen_data.py` 生成输入 `input/input_x.bin` 和 NumPy 参考结果 `output/golden.bin`。
- `CMakeLists.txt` 编译核函数 `sinh_custom.cpp` 和主机端程序 `main.cpp`。
- `main.cpp` 启动核函数，将结果写入 `output/output_z.bin` 并逐元素校验。

## NPU 实测结果

误差阈值为 `1e-6 + 1e-5 × abs(参考值)`。以下为终端输出，全部 16,384 个元素通过校验。

```text
x=1 sinh=1.1752 expected=1.1752
x=2 sinh=3.62686 expected=3.62686
x=5 sinh=74.2032 expected=74.2032
x=10 sinh=11013.2 expected=11013.2
[PASS] SinhTBuf 16384/16384
```
