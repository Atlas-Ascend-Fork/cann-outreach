# Relu · Ascend C 四维 FP16 算子

对连续 ND 输入张量逐元素计算 `y = max(x, 0)`。输入与输出均为 float16，形状均为 `[N4, N3, N2, N1]`。例如，形状为 `[1,1,1,4]` 的输入 `[-3, 0, 1.5, 8]` 对应输出 `[0, 0, 1.5, 8]`。

## 实现

Host 注册算子、检查输入秩、推导输出形状和类型，并将元素总数及每块长度传给 Kernel。核数按可用向量核数和数据块数取较小值。空张量启动一个核并直接返回。

Kernel 将连续存储的四维张量按每块 4096 个元素处理。编号为 i 的核从第 i 块开始，以启动核数为步长轮转。每块经过 GM → UB 搬入、向量 Relu、UB → GM 写回。尾块按实际有效字节数搬运，输出沿用输入形状。

## 构建

目标平台为 Linux、Atlas A2（Ascend 910B）与 CANN 8.x Ascend C 工具链。使用安装了对应开发组件的环境，准备 Bash、CMake 3.19+、编译器及 msopgen。在工程根目录运行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v msopgen
./build.sh
```

请按本机 Toolkit 的安装位置调整第一行。构建入口创建独立临时目录并打印路径。CMake 调用 msopgen 生成与本机 Toolkit 配套的工程骨架，将 op_host 和 op_kernel 中的实现覆盖到骨架，再构建自定义算子包。包位于所打印目录的 vendor-project/build_out 下。工具链和该目录需保留至构建完成。算子类型按题面注册为 Relu；验证时请在独立的自定义算子环境中明确调用本工程构建的实现。

## 验证

在目标设备上调用本算子，将同一次调用的输入、输出分别导出成连续的小端 FP16 二进制文件。验证脚本读取这两个文件，检查长度，并将输出逐元素与 NumPy 参考值比较。例如，对形状 [1, 2, 3, 683] 的输入执行：

```bash
python3 scripts/verify.py input.bin output.bin 1 2 3 683
```

脚本依赖 NumPy，适用于有限 FP16 输入。可混合负值、零和正值，并分别覆盖单元素、恰好 4096 个元素、带尾块的 4098 个元素以及跨多个核的大张量。上述命令用于目标环境中的后续验证。
