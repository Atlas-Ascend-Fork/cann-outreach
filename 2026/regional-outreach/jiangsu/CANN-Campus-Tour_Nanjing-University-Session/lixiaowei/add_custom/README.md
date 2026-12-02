# add_custom 二维半精度逐元素加法

输入 x 和 y 是形状相同的二维 ND 张量，元素类型为 float16。输出 z 与输入同形状、同类型，满足 z[i,j] = x[i,j] + y[i,j]。输入维度必须相等，不进行广播。

## 实现

注册类型为 AddCustom，设备入口为 add_custom。Host 核对两个维度，将总元素数作为 tiling 数据传给设备。一个向量核顺序处理连续内存，每块最多 2048 个元素。最后一块按实际字节数搬入、搬出，空张量不访问元素。

## 构建环境与命令

目标为 Linux 昇腾 910B 系列，使用带 msOpGen、Ascend C 编译器及对应算子包的 CANN 开发环境，另需 Bash、CMake 3.16 或更新版本及匹配的 C++ 工具链。请先按实际安装位置加载 CANN 的 set_env.sh，并确认 msopgen 在 PATH 中。在本工程根目录执行：

```bash
SOC=ascend910B1 bash build.sh
```

SOC 按实际 910B 芯片型号填写。脚本默认新建临时构建目录并打印路径；也可通过 BUILD_DIR 指定新的工程外目录。CMake 调用 msOpGen 生成设备对应的框架，将本工程的 Host、tiling 声明和 Kernel 放入框架，再执行框架的构建脚本。生成的算子安装包在打印目录的 AddCustom/build_out 下查找。

## 验证方法

在匹配的设备环境构建、安装生成的算子包并加载厂商环境后，用支持该包的 AscendCL 调用程序创建两个同形状的 FP16 ND 张量，通过生成的 aclnnAddCustomGetWorkspaceSize 和 aclnnAddCustom 执行算子并同步流。将实际输入和设备输出分别保存为 x.npy、y.npy、z.npy，保留原始形状和 float16 类型。在安装了 NumPy 的 Python 3 环境逐元素核对：

```bash
python3 scripts/verify.py x.npy y.npy z.npy
```

例如 x=[[1,-2,3],[4,5,-6]]、y=[[2,2,-1],[-4,0,6]] 时，应得到 [[3,0,2],[0,5,0]]。另可用形状 [3,683] 的小整数输入覆盖总长 2049、最后一块仅有一个元素的情形。形状 [2,3] 与 [3,2] 应被拒绝。比较脚本读取真实输出，不负责设备调用。

本次交付只生成源码，未编译、运行或执行测试。
