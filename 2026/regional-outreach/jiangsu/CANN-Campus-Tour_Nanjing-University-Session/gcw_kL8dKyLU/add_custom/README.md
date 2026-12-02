# add_custom 算子

基于 Ascend C 实现逐元素加法 `z = x + y`。输入 `x`、`y` 和输出 `z` 都是相同形状的二维 `float16` 张量，数据格式为 `ND`。调用示例使用 `[8, 128]`，共 1024 个元素。核函数以单核运行，每轮处理 128 个连续元素，启动时传入的总长度须为 128 的正整数倍。

- `op_host/main.cpp` 读取输入，调用核函数并校验输出。
- `op_kernel/add_custom.cpp` 实现搬入、向量加法和搬出。
- `scripts/init_data.py` 生成输入和参考结果。参考计算先把输入量化为 `float16`，加法后再舍入到 `float16`。
- `CMakeLists.txt` 和 `build.sh` 提供编译入口。

## 编译和运行

需要 Linux、昇腾 CANN Toolkit、CMake 3.16 及以上和 Python 3.6 及以上。运行 NPU 模式时，按 `npu-smi info` 和实际安装情况调整芯片型号与 CANN 路径。CPU 仿真模式依赖 CANN 的 `tikicpulib`，并使用对应型号的仿真库。

在工程根目录执行以下命令，先将示例中的环境脚本路径和芯片型号替换为运行环境的实际值。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 scripts/init_data.py
bash build.sh npu -DSOC_VERSION=Ascend910B1
./build-npu/add_custom data/x.bin data/y.bin data/golden.bin
```

使用 CPU 仿真库时，可运行以下命令。

```bash
bash build.sh cpu -DSOC_VERSION=Ascend910B1
./build-cpu/add_custom data/x.bin data/y.bin data/golden.bin
```

运行后保存 `out/z.bin`，并对这组有限输入逐元素比较 `float16` 结果。输出 `test pass` 表示全部 1024 个结果一致。构建和设备验证可参照 [CANN 核函数直调示例](https://asc.gitcode.com/guide/programming_guide/appendix/kernel_direct_call_from_sample.html)。
