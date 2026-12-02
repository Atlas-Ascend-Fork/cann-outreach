# add_custom 算子

`add_custom` 对两个同形状的二维 ND 张量执行逐元素运算 `z[i, j] = x[i, j] + y[i, j]`。`x`、`y` 和 `z` 都是 `float16`，形状均为 `[N2, N1]`，输入各维必须一致。CANN 注册类型为 `AddCustom`，核函数为 `add_custom`，单算子接口为 `aclnnAddCustom`。

Host 侧校验输入并将元素总数传给 Kernel。Kernel 按连续的 4096 个元素分块，由多个向量核分担任务。尾块在片上补齐，写回时按实际字节数搬运。

## 工程结构

| 路径 | 内容 |
| --- | --- |
| `op_host/` | 算子注册、输出推导、Tiling 和 Host 构建配置 |
| `op_kernel/` | Ascend C 核函数、共享 Tiling 数据结构和 Kernel 构建配置 |
| `scripts/` | 通过 ACLNN 调用算子的验证程序 |
| `build.sh` | 在工程外编译并生成安装包 |
| `CMakeLists.txt` | 根构建配置 |
| `README.md` | 使用说明 |

## 适用环境

- Linux x86_64 或 aarch64，目标为 Atlas A2 系列 `ascend910b`。
- CANN Toolkit 8.5.0、与 Toolkit 版本匹配的 `ascend910b` Kernels 包、昇腾驱动和固件。
- CMake 3.19 或更高版本、支持 C++17 的 GCC 和 `make`。

## 编译与安装

在工程根目录执行。按本机 Toolkit 的实际安装路径设置 `CANN_ROOT`，构建目录放在工程外。

```bash
CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
source "$CANN_ROOT/set_env.sh"
export ASCEND_CANN_PACKAGE_PATH="$CANN_ROOT"
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/add-custom-build.XXXXXX")
./build.sh "$BUILD_DIR"
find "$BUILD_DIR" -maxdepth 2 -name '*.run' -type f
```

在有权限的验证环境中运行上一步列出的 `.run` 安装包。使用默认安装位置时，单算子 API 位于 `$ASCEND_OPP_PATH/vendors/cann_camp_add_custom/op_api`。若指定了其他安装位置，下文的 `OP_API` 应改为实际路径。

## 验证方法

加载同一套 CANN 环境并安装算子包后，在有 `ascend910b` 设备的 Linux 上运行以下命令。验证程序使用设备 `0`，覆盖单元素、对齐输入、非对齐尾块、多块及多核场景，并逐元素比较 `float16` 结果。

```bash
OP_API="$ASCEND_OPP_PATH/vendors/cann_camp_add_custom/op_api"
export LD_LIBRARY_PATH="$OP_API/lib:$CANN_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
g++ -std=c++17 -O2 scripts/verify.cpp \
  -I"$CANN_ROOT/include" -I"$OP_API/include" \
  -L"$CANN_ROOT/lib64" -L"$OP_API/lib" \
  -lcust_opapi -lnnopbase -lascendcl -o "$BUILD_DIR/verify_add_custom"
"$BUILD_DIR/verify_add_custom"
```

预期各组形状分别输出 `PASS`，任一调用失败或结果不一致时返回非零状态。

参考 [Ascend C ACLNN 自定义算子快速入门](https://asc.gitcode.com/guide/programming_guide/advanced_programming/aclnn_operator_development/aclnn_quick_start.html) 和 [CANN 8.5.0 算子工程编译说明](https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00035.html)。
