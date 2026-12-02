# gcd123 自定义算子（AscendC）

基于 AscendC 框架开发的自定义算子 **gcd123**：对两个 4 维 ND 张量按 Broadcast 逐元素求最大公约数（GCD）。

## 1. 算子功能

| 项 | 说明 |
|---|---|
| 算子名称 | `gcd123`（核函数名 `gcd123`） |
| 输入 | `self`（REQUIRED）、`other`（REQUIRED） |
| 输出 | `out`（REQUIRED） |
| Shape | 输入均为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足标准 broadcast 关系（逐维相等或其中一维为 1）；`out` 的 Shape 即两者 broadcast 后的结果 |
| 数据类型 | `float16`（DT_FLOAT16） |
| 数据格式 | `ND` |

计算语义：

```
out[i] = gcd(round(|self[i]|), round(|other[i]|))
```

- float16 值取绝对值、四舍五入（0.5 远离零方向）到整数后，用欧几里得辗转相除法求 GCD，结果以 float16 写回。
- 零值按数学定义处理：`gcd(0, a) = |a|`，`gcd(a, 0) = |a|`，`gcd(0, 0) = 0`。
- NaN 按 0 处理，±Inf 截断到 65504（float16 最大精确整数）。
- 非法的 4 维 Shape（不可 broadcast、维数不为 4、动态维度）在 Host 侧 `InferShape` / Tiling 校验时返回失败。

## 2. 适用环境

- Linux（x86_64 / aarch64），Python 3，CMake ≥ 3.19，GCC ≥ 7.5。
- CANN Toolkit（需提供 `find_package(ASC)` 及 `npu_op_*` 构建接口，建议 CANN 8.5 或更新版本）。
- Atlas A2 系列（默认构建目标 `ascend910b`）。使用其他 AI 处理器系列时，需同时修改 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES` 与 `op_host/gcd123.cpp` 中 `AddConfig(...)`，并重新构建。
- 验证脚本依赖 `numpy`；NPU 端到端测试还需已安装算子包与 CANN 运行环境。

## 3. 目录结构

```
gcd123/
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 顶层构建配置（find_package(ASC) + npu_op_package）
├── README.md                   # 本说明
├── op_host/
│   ├── gcd123.cpp              # OpDef 注册、Broadcast InferShape、InferDataType、TilingFunc
│   ├── gcd123_tiling.h         # Host/Kernel 共享的 TilingData 定义
│   └── CMakeLists.txt          # aclnn/原型/Tiling 库构建
├── op_kernel/
│   ├── gcd123.cpp              # AscendC 核函数：Broadcast 索引映射 + 欧几里得 GCD
│   └── CMakeLists.txt          # Kernel 二进制构建
└── scripts/
    ├── golden.py               # NumPy 参考实现（golden 数据）
    ├── gen_data.py             # 生成 float16 二进制测试数据
    ├── verify_result.py        # 比对输出与 golden
    ├── test_gcd123.py          # 无需 NPU 的自测（广播规则 + golden + 数据管线）
    └── test_aclnn.cpp          # 可选：基于 aclnn 接口的 NPU 端到端测试
```

## 4. 编译命令

```bash
source /usr/local/Ascend/cann/set_env.sh     # 按实际安装路径调整
cd /path/to/gcd123
./build.sh ascend910b                        # 第一个参数：构建目标；第二个参数可选：vendor 名
# 等价的手动命令：
# cmake -S . -B build_out -DCMAKE_BUILD_TYPE=Release -DASCEND_SOC_SERIES=ascend910b
# cmake --build build_out --target binary package -j$(nproc)
```

产物位于 `build_out/custom_opp_*.run`，安装：

```bash
./build_out/custom_opp_*.run
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/gcd123_vendor/op_api/lib:${LD_LIBRARY_PATH}
```

> 本工程按要求仅提供源码与脚本，未执行编译、运行或算子测试。

## 5. 验证方法

### 5.1 无需 NPU 的参考逻辑自测

```bash
cd /path/to/gcd123
python3 scripts/test_gcd123.py
```

覆盖：4 维 broadcast 推导（含非法 shape）、GCD 边界值、golden 计算、二进制数据生成与回读。

### 5.2 生成数据并比对算子输出

```bash
python3 scripts/gen_data.py                        # 生成 test_data/case1..case5
python3 scripts/gen_data.py --case 3               # 只生成指定用例
python3 scripts/gen_data.py --self 1,3,4,1 --other 2,1,4,8 --outdir ./my_case
```

每个用例目录包含 `self.bin`、`other.bin`、`golden.bin`、`shape_info.txt`。将 `self.bin` / `other.bin` 作为算子输入、输出保存为 `out.bin` 后：

```bash
python3 scripts/verify_result.py --dir ./test_data/case3 --out ./out.bin
# 全部一致时打印 PASS，元素个数或数值不一致时打印 FAIL 并返回非零退出码
```

### 5.3 NPU 端到端测试（可选）

`scripts/test_aclnn.cpp` 通过构建时自动生成的 aclnn 接口直接调用算子，内置 4 个 broadcast 用例并与 CPU 参考结果逐元素比对。算子包安装后按文件头部注释中的命令编译运行：

```bash
g++ -std=c++17 scripts/test_aclnn.cpp \
    -I${CANN_INSTALL_PREFIX}/include \
    -I${ASCEND_OPP_PATH}/vendors/gcd123_vendor/op_api/include \
    -L${CANN_INSTALL_PREFIX}/lib64 \
    -L${ASCEND_OPP_PATH}/vendors/gcd123_vendor/op_api/lib \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,${ASCEND_OPP_PATH}/vendors/gcd123_vendor/op_api/lib \
    -o test_gcd123_aclnn
./test_gcd123_aclnn
```

全部用例通过时打印 `ALL TESTS PASSED`。

## 6. 实现要点

- Host 侧 `InferShape` 逐维校验并推导输出 Shape；Tiling 再次校验 broadcast 关系，并把 self/other/out 三个 4 维 Shape 与输出元素总数下发给 Kernel。
- Kernel 将输出线性下标拆成 4 维下标 `(i4, i3, i2, i1)`；输入维度为 1 时该维下标折叠为 0，从而得到正确的 broadcast 偏移。
- 输出按线性区间平均分配到 8 个 AI Core；每个 Core 的区间按 32 个 float16（64 字节 DataCache 行）对齐，避免标量 GM 写跨核覆盖。
- TilingData 为 Host/Kernel 共享的普通 C++ 结构体，使用官方示例中的 `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 约定。
