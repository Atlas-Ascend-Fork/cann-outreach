# AddCustom — Ascend C 自定义算子（逐元素加法，完整工程）

**z = x + y**：对两个 2 维 float16 ND 张量做逐元素加法。

本工程为 **手写 CMakeLists** 的自定义算子工程（CANN 官方"Aclnn 算子工程化开发快速入门"路径），
工程包含全部文件，**不依赖 msopgen 生成**，可直接编译、部署、验证。

## 算子规格

| 项目 | 说明 |
|------|------|
| 算子类型名 | `AddCustom`（kernel 入口按命名规则自动匹配为 `add_custom`） |
| 功能 | 逐元素加法 z = x + y |
| 输入 | `x`, `y`：2 维 `[N2, N1]`，`float16`，`ND` |
| 输出 | `z`：2 维 `[N2, N1]`，`float16`，`ND` |
| 编程框架 | Ascend C（AI Core 向量，双缓冲流水线） |
| Shape 约束 | **任意 2D shape**（kernel 向上取整分块 + 尾部处理） |

## 工程结构

```
AddCustom/
├── CMakeLists.txt            # 顶层：声明算子包（npu_op_package）
├── add_custom.json           # 算子原型定义（msopgen 备选路径用）
├── op_host/
│   ├── CMakeLists.txt        # 生成 aclnn 代码 + 编译 host 侧库
│   └── add_custom.cpp        # 完整 host 侧：TilingFunc + InferShape/InferDataType + OpDef 原型注册
├── op_kernel/
│   ├── CMakeLists.txt        # 编译核函数
│   ├── add_custom.cpp        # kernel 实现（双缓冲流水线，任意 2D shape）
│   └── add_custom_tiling.h   # TilingData（host/kernel 共用）
└── test/
    ├── CMakeLists.txt        # 验证程序构建配置
    └── main.cpp              # 多 shape 验证（aclnn 单算子 API）
```

## 前置条件
- Linux x86_64 + 昇腾 NPU（如 Ascend 910B / 310B）
- CANN 工具包已安装（提供 `ASC` CMake modules，`find_package(ASC REQUIRED)` 可找到）
- CMake ≥ 3.19，GCC/G++ ≥ 7.5，Python（与 CANN 版本要求一致），Make

## 编译、部署、验证

```bash
# 0. 加载 CANN 环境（每次新终端都要执行）
source /usr/local/Ascend/cann/set_env.sh

# 1. 编译（在 AddCustom/ 目录下）
cmake -S . -B build
cmake --build build --target binary package --parallel 8
# 成功后 build/ 目录生成 custom_opp_*.run 算子包

# 2. 部署算子包（安装到 $ASCEND_OPP_PATH/vendors/customize/）
./build/custom_opp_*.run

# 3. 设置单算子 API 库路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH

# 4. 构建并运行验证程序
cd test && mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make -j
cd ../..
./test/output/execute_add_op
# 预期输出：
#   shape [8 x 2048] (官方样例规模): PASS
#   shape [32 x 32] (常规 2D): PASS
#   shape [17 x 33] (非整除): PASS
#   shape [3 x 5] (非整除小数据量): PASS
#   shape [1 x 8] (小于核数): PASS
#   test pass (all 5 shapes)
```

## 构建目标配置（芯片型号）

两处需保持一致（本工程默认 `ascend910b`，如芯片不同请替换为实际系列，如 `ascend310b`）：

| 位置 | 文件 | 内容 |
|------|------|------|
| 1 | `op_host/add_custom.cpp` | `.AddConfig("ascend910b")` |
| 2 | `CMakeLists.txt`（顶层） | `set(ASCEND_SOC_SERIES "ascend910b" ...)`，或 `cmake -DASCEND_SOC_SERIES=...` 覆盖 |

## 关键参数

| 参数 | 位置 | 默认值 | 说明 |
|------|------|--------|------|
| `NUM_BLOCKS` | op_host/add_custom.cpp | 8 | 参与计算的 AI Core（向量 block）数 |
| `TILE_NUM` | op_host/add_custom.cpp | 8 | 每个核上的数据分块数 |
| `BUFFER_NUM` | op_kernel/add_custom.cpp | 2 | 双缓冲份数（搬运/计算流水线） |

- 单块长度 = `ceil(ceil(totalLength / NUM_BLOCKS) / TILE_NUM)` 个元素；
  3 个队列缓冲 × 块长 × 2 字节须放入 AI Core 的 UB，数据量更大时调小 `TILE_NUM`。
- 官方快速入门的手动同步版本（`SetFlag`/`WaitFlag` + 编译期 `STATIC_TILE_LENGTH`）峰值性能更高，
  但要求 `totalLength = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH` 严格成立
  （如 8×8×2×128 = 16384）；本工程采用 TQue 队列版本，用少量性能换取任意 shape 支持。

## 备选路径：msopgen 生成骨架

如偏好工具生成骨架：

```bash
msopgen gen -i add_custom.json -c ai_core-<soc_version> -lan cpp -out AddCustomGen
# 再将本工程的 op_host/add_custom.cpp、op_kernel/ 下三个文件覆盖进生成工程
```

## 部署产物结构

部署后位于 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        // 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       // 核函数二进制（.o）和 Tiling 动态库
├── scripts       // 算子包维护脚本
└── version.info  // 版本信息
```
