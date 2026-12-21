# Lab 3 · AddRelu 向量算子

对两个长度为 16384 的 float32 向量逐元素计算 `z[i] = max(x[i] + y[i], 0)`。原工程在 HiDevLab 的 Ascend 910B3 上运行，使用 openEuler 24.03、CANN 9.2.2、CMake 3.31.12、Python 3.12 和 NumPy。

## 在 NPU 上复现

在已加载 CANN 环境变量并可访问 NPU 的终端中，进入本目录执行以下命令。

~~~bash
bash run.sh -r npu -v Ascend910B3
~~~

省略参数时使用相同配置。脚本重新生成输入和参考值，创建独立的 build_run.* 目录，单线程编译并执行主程序。这样可以避免复用旧的中间文件。每次构建都会保留目录，便于检查。当前运行脚本仅支持 NPU 模式。

## 实现与检查

1. scripts/gen_data.py 使用固定种子 2026 生成范围为 [-10, 10] 的输入。前四项覆盖负和、零和、正和与异号相加，参考结果为 0、0、20、4。
2. addrelu_custom.cpp 将任务分给 8 个 Block，每个处理 2048 个元素。每次搬入 128 个元素，通过双缓冲队列衔接 CopyIn、AscendC::AddRelu 和 CopyOut。
3. main.cpp 调用 ACL 分配内存并启动核函数，同步后把结果写入 output/output_z.bin，与 output/golden.bin 逐项比较。遇到非有限值或绝对误差超过 1e-6 + 1e-5 × |参考值| 时返回非零状态。

## 实测结果

手动在全新 build_clean 目录中使用 -j1 编译并运行，终端输出如下。

~~~text
[PASS] AddRelu 16384/16384
~~~

本组输入的所有元素都通过误差检查。构建目录、输入和输出文件由脚本生成，提交时仅保留源码、配置、脚本和说明。
