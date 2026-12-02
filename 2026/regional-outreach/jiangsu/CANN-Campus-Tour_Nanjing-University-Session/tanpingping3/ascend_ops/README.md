# Ascend C 的五个 ND float16 算子

本工程面向 Linux、Ascend 910B 系列和带有 Ascend C Kernel 直调 CMake 模块的 CANN 8.x Toolkit，默认 SoC 为 Ascend910B1。调用方使用 nd_ops.h 中的 C++ 接口和已有的 ACL stream 提交计算。各算子处理行主序、连续存储的 ND float16 张量，形状参数从最外维排列到最内维。

## 编译与设备验证

在安装了匹配的 CANN Toolkit、算子包与驱动的机器上，解压后进入 ascend_ops 目录执行以下命令。若 Toolkit 安装在其他目录，请修改第一行的路径。SOC_VERSION 应与实际 910B 芯片型号一致。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" -DSOC_VERSION=Ascend910B1
cmake --build build --parallel
./build/check_ops
```

构建目标 nd_kernels 包含五个设备内核，nd_ops 提供异步提交接口。check_ops 在设备 0 上分配内存，执行五个算子，同步并逐项比较结果。全部匹配时输出 `PASS: five ND float16 kernels`。多核和尾块用例包含 8,193 个元素。

## 接口与数值约定

| Host 接口 | 输入和输出 | 运算 |
|---|---|---|
| AddCustom | 两个相同形状的二维张量和一个同形输出 | 逐元素加法 |
| Atanh | 一个四维输入和一个同形输出 | 双曲反正切，采用 float32 中间计算并转回 float16 |
| Gcd123 | 两个可广播的四维输入和一个广播形状的输出 | 逐元素计算两个整数绝对值的最大公约数 |
| Relu | 一个四维输入和一个同形输出 | 逐元素计算 max(x, 0) |
| InplaceRsqrt | 一个四维输入，结果覆盖同一设备缓冲区 | 使用向量 Rsqrt(self, self, count) 在 LocalTensor 中原位计算倒平方根，并写回原地址 |

GcdOutputShape 在 Host 上推导输出形状。每一轴的两个维度应相等，或其中一个为 1。例如，[2,1,3,1] 与 [1,4,1,5] 的输出为 [2,4,3,5]。广播轴以零步长访问。gcd123 使用一个核运行欧几里得算法。浮点存储的有限整数均可参与运算，gcd(0,0) 为 0，有小数部分的数、无穷和 NaN 使对应位置输出 NaN。

Atanh 的实数定义域为 (-1,1)。期望边界值为 atanh(−1) = −∞、atanh(1) = +∞，超出该区间及边界的输入期望返回 NaN。在接近零的位置，计算使用 atanh(t)/t 的局部近似以降低相消误差。InplaceRsqrt 使用芯片原生的近似倒平方根指令，按向量处理每个分块。

调用方用 aclrtMalloc 分配设备缓冲区，每个元素占 2 字节。除 InplaceRsqrt 外，各输出应独立分配。Gcd123 的输出缓冲区应按 GcdOutputShape 返回的形状分配。每个非空输出最多支持 2³²−1 个元素，合法空张量直接返回成功。Host 接口返回提交状态，读取结果或回收内存前需调用 aclrtSynchronizeStream 并检查返回值。完整调用示例见 check_ops.cpp。

## 验证范围

交付前在 macOS 上以主机端 API 替身运行了 check_ops，检查形状、广播索引、数值计算与内存边界。另以 NumPy 检查了全部 65,536 个 float16 位模式的 Atanh 计算公式，有限结果与双精度参考值舍入到 float16 后最多相差 1 ULP。实际 CANN 编译、指令精度与设备同步须在目标环境运行上述命令验证。

编译方式可参阅[昇腾 Kernel 直调指南](https://asc.gitcode.com/guide/programming_guide/appendix/kernel_direct_call_from_sample.html)。Rsqrt 的精度和地址重叠约束见[昇腾 Rsqrt 文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC3alpha003/apiref/opdevgapi/atlasascendc_api_07_0033.html)。
