# Lab5 · 算子工程化开发及整网调用

本实验在 Ascend 910B3 上实现 LeakyReluCustom，先用 ACLNN 验证单算子，再替换 PyTorch 分类网络的激活层，比较替换前后的预测。

## 算子与网络

- 输入 x 和输出 y 均为 ND 格式的 float32 张量，形状为 (8, 200, 1024)。负数乘以属性 a，非负数原样输出。本次取 a = 0.1。
- [算子描述](LeakyReluCustom.json) 用于生成工程模板。[主机端](LeakyReluCustom/op_host/leaky_relu_custom.cpp) 将数据均分给 8 个核，每核处理 100 轮，每轮 2048 个元素。[核函数](LeakyReluCustom/op_kernel/leaky_relu_custom.cpp) 用双缓冲搬运数据，用 TBuf 暂存负数部分。
- [FrameworkLaunch](FrameworkLaunch/main.cpp) 调用安装包提供的 ACLNN 接口，对照 CPU 结果逐项校验。
- [PyTorch 适配](TorchLaunch/verify.py) 用 torch.library 注册 lab5::leaky_relu，通过 [C++ 接口](TorchLaunch/bridge.cpp) 在 NPU 流上调用自定义算子。适配层仅支持上述固定形状的前向推理。
- [整网实验](TorchLaunch/network.py) 使用固定随机种子 2026。将 64 维特征映射到 1024 维，经过 LeakyReLU、序列均值池化和 10 类线性分类头。复用同一组输入和权重，仅替换激活层。

## HiLab 复现

实测环境为 openEuler aarch64、CANN 9.2.2、GCC 12.3.1、CMake 3.31.12、Python 3.12。先加载 CANN 环境。PyTorch 部分使用 torch 2.12.0+cpu、torch-npu 2.12.0.post3、ninja 1.13.2，请激活相应虚拟环境。

在本 README 所在目录执行下列命令。msopgen 曾在中文路径下报错，因此将源码复制到新建的英文工作目录中运行。提交的工程已补全，无需重新生成模板。

~~~bash
work=$(mktemp -d /workspace/lab5.XXXXXXXX) &&
cp -r LeakyReluCustom LeakyReluCustom.json FrameworkLaunch TorchLaunch "$work/" &&
cd "$work" &&
(cd LeakyReluCustom && bash build.sh) &&
bash LeakyReluCustom/build_out/custom_opp_openEuler_aarch64.run --install-path="$work/opp" &&
bash FrameworkLaunch/run.sh &&
bash TorchLaunch/run.sh
~~~

如需查看初始模板，可在英文工作目录下单独运行以下命令，输出到独立目录以保留实现。

~~~bash
msopgen gen -i "$PWD/LeakyReluCustom.json" -c ai_core-ascend910b -lan cpp -out "$PWD/TemplateOnly"
~~~

## 运行记录

| 验证 | 实测结果 |
| --- | --- |
| FrameworkLaunch 对照 CPU | 1,638,400 / 1,638,400 通过，最大绝对误差 0 |
| PyTorch 对照原生激活层和 CPU 公式 | 1,638,400 / 1,638,400 通过，与原生算子的最大绝对误差 0 |
| 整网替换 | npu:0 上调用自定义算子 1 次，80 个输出分数的最大绝对误差 0，8 个样本的预测类别全部一致 |

以上记录来自 /workspace/Lab5_temp 的实测。整网结果衡量同一模型替换前后的一致性，未测量真实数据集的分类准确率或训练性能。
