# add_custom | 二维半精度逐元素加法

给定形状相同的两个二维张量 x 和 y，输出 z[i,j] = x[i,j] + y[i,j]。
例如 x 为 [[1, -2], [3, 4]]，y 为 [[0.5, 2], [1, -1]]，则 z 为 [[1.5, 0], [4, 3]]。

## 接口与实现

- 算子类型 AddCustom，核函数 add_custom，单算子调用接口 aclnnAddCustom。
- 三个张量均为连续 ND、float16、形状 [N2, N1]。不支持广播。两维必须为正，元素总数最多为 4294967295，并受设备内存容量限制。
- Host 校验维数、形状和类型，按每块 4096 个元素划分任务。实际核数取可用向量核数和块数中较小者。
- 各核轮流处理完整的数据块。末块按实际字节数用 DataCopyPad 搬入、写回，Add 只计算有效元素。双缓冲的三个队列共占 48 KiB 数据空间。

### 分块示例

以 910B 为例，设可用向量核数为 20，tileSize = 4096：

- 输入 [64, 64] = 4096 个元素 → 1 个完整块，仅 1 核参与计算，无尾块。
- 输入 [1, 4097] = 4097 个元素 → 2 块：第 0 块为完整块（4096 个元素，搬入 8192 字节 × 2 输入），第 1 块为尾块（1 个元素，搬入 2 字节 × 2 输入）。2 核参与，每核各处理一块，尾块用 DataCopyPad 按实际有效字节搬运，Add 只计算 1 个元素。
- 输入 [513, 1025] = 526125 个元素 → 128 个完整块 + 1 个尾块（5053 个元素），20 核轮流处理，每核约 6–7 块，尾块按实际大小搬运。

## 适用环境

- **硬件**：Ascend 910B，配套驱动。
- **软件**：CANN 9.0 Toolkit 及对应算子包，需支持 ASC 的 npu_op_package 构建接口。CMake 3.16+、支持 C++17 的 g++、Bash 及 CANN 所需的 Python 依赖。
- 先加载本机安装目录的 set_env.sh，使 ASCEND_HOME_PATH 指向 Toolkit 根目录。

## 构建与安装

从工程根目录执行以下命令。构建产物默认位于工程旁边的 build_add_custom 目录，可用 BUILD_DIR 指定独立的绝对路径。

```bash
bash build.sh
```

从输出中找到本次生成的 .run 完整路径，运行下列命令安装到当前用户可写的独立目录。将引号内的路径换成实际文件名。

```bash
bash "/path/to/custom_opp.run" --install-path="$HOME/campus_opp"
```

## 在 NPU 上验证

在安装目录中找到含 op_api 子目录的 campusadd 文件夹，作为脚本参数。以下为典型路径，具体以安装输出为准。

```bash
bash scripts/verify.sh "$HOME/campus_opp/vendors/campusadd"
```

脚本先编译验证程序，再在逻辑设备 0 上调用已安装的算子。输入为可精确表示的正负二进制小数，输出初值设为 -128，便于发现漏写。主机逐元素计算参考和并核对返回值。五个形状依次为 [1,1]、[3,17]、[64,64]、[1,4097]、[513,1025]，覆盖单元素、非对齐、整块、尾块和多核循环。每项匹配才会输出 PASS。失败时脚本以非零状态退出，报告出错的接口或首个不匹配的坐标。

## 文件清单

| 文件 | 用途 |
| --- | --- |
| CMakeLists.txt | 配置目标芯片与算子包 |
| build.sh | 配置、编译和打包 |
| README.md | 接口、环境及验证说明 |
| op_host/CMakeLists.txt | 生成调用接口和 Host 库 |
| op_host/add_custom.cpp | 注册、推导及分块 |
| op_host/add_custom_tiling.h | Host 与 Kernel 共享的分块字段 |
| op_kernel/CMakeLists.txt | 构建核函数 |
| op_kernel/add_custom.cpp | 搬运、向量加法与写回 |
| scripts/verify.sh | 编译和调用验证程序 |
| scripts/verify.cpp | 构造输入、运行算子与逐元素核对 |