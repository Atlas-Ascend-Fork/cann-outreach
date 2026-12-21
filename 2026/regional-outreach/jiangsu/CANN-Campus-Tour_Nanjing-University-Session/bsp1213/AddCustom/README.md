# AddCustom 算子开发工程

## 1. 算子功能

`AddCustom` 是基于 Ascend C 编程语言实现的逐元素加法自定义算子:

- 数学公式: **z = x + y**
- 输入: `x`、`y`,均为 shape `[N2, N1]` 的二维张量
- 输出: `z`,shape 与 x、y 相同的二维张量
- 数据类型: `float16`(half)
- 数据格式: `ND`
- 约束: 当前实现按双缓冲分块处理,`N2 * N1`(元素总数)需为 **128 的整数倍**(默认 `BLOCK_DIM=1`、`TILE_NUM=8`,float16 下单次搬运要求 32B 对齐即 16 个元素)

## 2. 适用环境

| 项 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器(默认配置为 Ascend 910B 系列) |
| CANN | CANN 8.0 及以上版本(提供 ASC CMake modules 与 `npu_op_*` 接口) |
| 操作系统 | Linux(x86_64 / aarch64) |
| 依赖 | cmake >= 3.19、Python 3(numpy,用于脚本) |

> 如目标处理器不是 ascend910b 系列,请同步修改:
> - `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 默认值
> - `op_host/add_custom.cpp` 中 `AddConfig("ascend910b")`

## 3. 工程结构

```text
AddCustom
├── op_host/                      # Host侧实现
│   ├── add_custom_tiling.h       # Host/Kernel共用的Tiling数据结构
│   └── add_custom.cpp            # 算子原型注册、shape推导、Tiling实现
├── op_kernel/                    # Kernel侧实现
│   └── add_custom.cpp            # 核函数实现(双缓冲流水)
├── scripts/                      # 辅助及验证脚本
│   ├── gen_data.py               # 测试数据生成脚本
│   └── verify_result.py          # 结果精度比对脚本
├── build.sh                      # 编译入口脚本
├── CMakeLists.txt                # 构建配置(npu_op_*接口)
└── README.md
```

## 4. 编译方法

```bash
# 1. 配置CANN环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译(在工程根目录执行)
bash build.sh

# 或指定处理器系列
bash build.sh -DASCEND_SOC_SERIES=ascend910b
```

编译成功后,在 `build_out/` 目录下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

## 5. 部署与验证方法

### 5.1 部署算子包

```bash
cd build_out
./custom_opp_<os>_<arch>.run    # 安装到 $ASCEND_OPP_PATH/vendors/customize/
```

### 5.2 生成测试数据

```bash
python3 scripts/gen_data.py 16 256
# 生成 scripts/input/input_x.bin、input_y.bin、golden_z.bin
```

### 5.3 调用与结果验证

部署后可通过 aclnn 单算子 API(`aclnnAddCustom`,由编译过程自动生成)在 NPU 上调用算子,得到实际输出 `output_z.bin` 后,使用验证脚本比对:

```bash
python3 scripts/verify_result.py output_z.bin scripts/input/golden_z.bin
```

输出 `test pass` 表示 NPU 计算结果与期望结果一致(最大绝对误差 <= 1e-2)。

## 6. 实现说明

- **Host 侧**(`op_host/add_custom.cpp`):完成算子原型注册(输入 x/y、输出 z,float16/ND)、InferShape/InferDataType 推导,以及 Tiling 计算(数据总量、分块数下发给 Kernel)。
- **Kernel 侧**(`op_kernel/add_custom.cpp`):采用 `TPipe` + `TQue` 双缓冲流水(`BUFFER_NUM=2`),按 CopyIn → Compute → CopyOut 三阶段处理,`Add` 接口完成向量加法,充分重叠搬运与计算以提升吞吐。
