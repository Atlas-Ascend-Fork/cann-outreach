# add_custom 算子工程

基于 Ascend C 实现的逐元素加法算子，计算公式：`z = x + y`。

## 算子规格

| 项目 | 规格 |
| --- | --- |
| 算子名称 | add_custom |
| 输入 | x（float16，ND）、y（float16，ND） |
| 输出 | z（float16，ND） |
| Shape | 2 维 [N2, N1]，z 的 shape 与 x、y 相同 |
| 数据类型 | float16 |
| 数据格式 | ND |

## 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # host 侧：算子原型注册 + Tiling 实现
│   └── add_custom_tiling.h     # Tiling 数据结构定义（host/kernel 共享）
├── op_kernel/
│   └── add_custom.cpp          # device 侧：Ascend C kernel 实现
├── scripts/
│   ├── gen_data.py             # 生成测试输入与 golden 数据
│   └── verify_result.py        # 输出与 golden 精度比对
├── build.sh                    # 一键编译脚本
├── CMakeLists.txt              # 工程构建配置
└── README.md
```

## 并行与分片策略

- **多核并行**：Tiling 固定使用 `BLOCK_DIM = 2` 个 AI Core，按元素总数均分两段，每个 Core 处理一段连续数据。
- **核内分片**：每个 Core 将自己的数据均分为 `TILE_NUM = 8` 片，单片长度通过 Tiling 结构传递给 kernel。
- **流水线**：kernel 采用 `CopyIn -> Compute -> CopyOut` 三级流水，输入/输出队列深度 `BUFFER_NUM = 2`（双缓冲），搬运与计算重叠执行。

Tiling 数据结构（`AddCustomTilingData`）：

| 字段 | 含义 |
| --- | --- |
| totalLength | 输入张量元素总数 |
| tileLength | 每个 Core 单次搬运/计算的分片长度 |

## Shape 约束

Tiling 中要求元素总数满足：

```
totalLength % (BLOCK_DIM * TILE_NUM * 16) == 0，即 totalLength % 256 == 0
```

其中 16 为 float16（2 字节）下 32 字节对齐搬运的最小元素数。不满足时 Tiling 返回失败。
例如 `[8, 2048]`（8192 个元素）、`[2, 1024]`（2048 个元素）均满足；gen_data.py 默认使用 `[8, 2048]`。

## 环境依赖

- CANN Toolkit 8.0 及以上版本（需要 ccec 编译器、register/exe_graph 头文件与库）
- CMake >= 3.10
- Python 3 + numpy（仅数据生成与验证需要）

在 Atlas 开发环境中先执行 `source ${ASCEND_HOME_PATH}/bin/set_env.sh`。

## 编译

```bash
bash build.sh
```

- 默认目标芯片为 `ascend910b`，可通过环境变量切换，例如：`SOC_VERSION=ascend310b bash build.sh`
- 产物：`build/libadd_custom.so`（host 侧）、`build/kernels/add_custom.o`（device 侧 kernel）

## 数据生成与验证

```bash
python3 scripts/gen_data.py                 # 生成 scripts/data/{input_x,input_y,golden_z}.bin
```

在 Atlas 设备上通过单算子调用（ACL 接口 `aclSetAclOpExecutor.../aclExecute` 或 msopst）执行算子后，将输出与 golden 比对：

```bash
python3 scripts/verify_result.py <算子输出z的bin文件> scripts/data/golden_z.bin
```

比对标准：逐元素完全一致（加法为精确运算）。
