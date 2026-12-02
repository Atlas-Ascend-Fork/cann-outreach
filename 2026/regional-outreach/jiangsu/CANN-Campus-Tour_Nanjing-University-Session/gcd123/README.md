# gcd123 算子（Ascend C 自定义算子工程）

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123`（核函数名 `gcd123`，OpType 注册名 `Gcd123`） |
| 功能描述 | 求最大公约数：对输入 `self`、`other` 逐元素计算 GCD，输出 `out` |
| 数学公式 | `out = gcd(self, other)`（欧几里得算法） |
| 输入 | `self`: [N4, N3, N2, N1]，float16，ND；`other`: 可与 self 广播的 shape，float16，ND |
| 输出 | `out`: 广播后 shape，float16，ND |
| Broadcast 要求 | `self` 与 `other` 满足 broadcast 关系；`out` 的 shape 与广播后 shape 一致 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 开发框架 | Ascend C（CANN 自定义算子工程，op_host / op_kernel 分层） |

## 2. 工程结构

```
gcd123/
├── CMakeLists.txt              # 顶层：find_package(ASC) + npu_op_package（RUN 部署包）
├── README.md
├── op_host/
│   ├── CMakeLists.txt          # Host 库构建（aclnn / 原型 / Tiling 三类库）
│   ├── gcd_custom.cpp          # 算子注册 + shape 推导 + Tiling（含广播 stride 计算）
│   └── gcd_custom_tiling.h     # TilingData 定义（Host/Kernel 共享，msOpGen 规范文件）
├── op_kernel/
│   ├── CMakeLists.txt          # Kernel 库构建（OP_TYPE + 自定义 KERNEL_FILE）
│   └── gcd_custom.cpp          # Ascend C kernel（欧几里得算法实现）
└── scripts/
    ├── test_gcd.py             # Python 单元测试（6 种 broadcast 场景）
    └── run_test.sh             # 一键构建 + 部署 + 测试
```

> 说明：`gcd_custom_tiling.h` 与顶层 `CMakeLists.txt` 是自定义算子工程规范要求的最小补充文件（共享 Tiling 定义与编译入口），其余文件与目标结构一一对应。

## 3. 设计说明

### 3.1 广播 stride 计算（op_host）

- 输入 shape 不足 4 维时**右对齐**，高维补 1；输出 `out[i] = max(self[i], other[i])`。
- 某维为 1 时该维步长记 **0**（广播维），否则步长 = 本张量低维元素总数。因此行内步长 `stride3 ∈ {0, 1}`。
- Tiling 将输出按"行"划分（一行 = 最内维 `N1` 个连续元素），行间多核并行（`BLOCK_DIM = 8`，核数可在 `TilingFunc` 中调整），并序列化保存：输出 shape、总行数、每核行数、两输入的 4 维步长。

### 3.2 Kernel 实现（op_kernel）

- `Init`：按核号取行区间（越界裁剪为空核），设置 GlobalTensor 与三级流水队列（双 Buffer，tile 最大 8192 元素）。
- `Process`：行号 → `(N4, N3, N2)` 坐标（除法/取模解码）→ 两输入行基地址 → 逐 tile 调用 `CopyIn / Compute / CopyOut`。
- `CopyIn`：行内连续（stride3=1）直接 `DataCopy`；广播行（stride3=0）从 Global Memory 读单个标量后标量填充，两种路径统一封装在 `CopyBlock`。
- `Compute`：float16 → int32，**欧几里得算法**（`gcd(a,b) = gcd(b, a mod b)`，含负数取绝对值，约定 `gcd(0,0)=0`），结果转回 float16。
- `CopyOut`：结果行内连续，直接 `DataCopy` 回 Global Memory。

### 3.3 测试场景（scripts/test_gcd.py）

| # | 场景 | self shape | other shape | 输出 shape |
| --- | --- | --- | --- | --- |
| 1 | 同 shape | [2,2,2,2] | [2,2,2,2] | [2,2,2,2] |
| 2 | 标量广播 | [2,2,2,2] | [1,1,1,1] | [2,2,2,2] |
| 3 | 高维广播 | [2,2,2,2] | [1,1,2,2] | [2,2,2,2] |
| 4 | 2 维输入 | [2,2,2,2] | [2,2] | [2,2,2,2] |
| 5 | 双向广播 | [1,2,1,2] | [2,1,2,1] | [2,2,2,2] |
| 6 | 前维广播 | [2,2,2,2] | [2,1,1,1] | [2,2,2,2] |

测试内容：用 numpy 复现 Host 侧 stride/shape 算法并与 numpy 原生广播语义交叉验证；生成各场景 `input_self.bin / input_other.bin / golden_out.bin`（含 `gcd(0,x)=x`、互质等边界值）供 NPU 端到端比对。

## 4. 环境准备

1. 安装 CANN（开发参考环境：CANN 8.0.0.alpha003 + Ascend 910B3，与其他 8.x 版本同理）。
2. 设置环境变量：`source $INSTALL_DIR/set_env.sh`（例如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`）。

## 5. 一键构建 + 测试

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd gcd123
bash scripts/run_test.sh
```

手动分步：

```bash
# 1. 编译（生成算子部署包）
mkdir -p build && cd build
cmake ..            # 更换型号：cmake -DASCEND_SOC_SERIES=ascend310p ..
make -j
# 2. 部署算子包
bash build/*.run
# 3. 单元测试
python3 scripts/test_gcd.py
```

## 6. 注意事项

- CMake 使用 CANN 提供的 `npu_op_*` 编译接口；`ASCEND_SOC_SERIES` 需与实际处理器型号一致（`npu-smi info` 可查）。
- 算子按 4 维设计（维度不同的输入走右对齐广播）；超过 4 维的输入在 `InferShape` 中返回失败。
- Kernel 中 `GET_TILING_DATA` 的解析依赖 Kernel 库对 Tiling 库的编译依赖（`TILING_LIBRARY cust_optiling`），保持现有 CMake 配置即可。
- float16 参与整数运算时先取值转 int32，测试用例取值均为 float16 可精确表示的整数；如需支持超大整数或向量化取模优化，可在 `Compute` 中扩展。
