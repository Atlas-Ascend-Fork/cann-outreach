# Relu 算子（Ascend C）

## 1. 算子功能

Relu 算子实现 ReLU（Rectified Linear Unit）激活函数，对输入张量逐元素计算：

```
y = max(0, x)
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | Relu |
| 输入 | `x`：4 维张量 `[N4, N3, N2, N1]`，float16，ND 格式 |
| 输出 | `y`：与输入 `x` 同 shape、同 dtype、同格式 |
| 计算 | `y[i] = max(0, x[i])`，逐元素 |
| 数据流 | GM → UB（DataCopy）→ VEC 计算（Relu）→ UB → GM（DataCopy） |

## 2. 工程目录结构

```
relu/
├── build.sh               # 构建入口脚本
├── CMakeLists.txt         # 顶层构建配置（定义算子包）
├── README.md              # 本说明文档
├── op_host/               # Host 侧实现
│   ├── CMakeLists.txt     # Host 侧构建配置（Tiling 库 / aclnn 库 / 原型库）
│   ├── relu.cpp           # 算子原型注册、Shape 推导、Tiling 实现
│   └── relu_tiling.h      # TilingData 结构定义（Host / Kernel 共用）
├── op_kernel/             # Kernel 侧实现
│   ├── CMakeLists.txt     # Kernel 构建配置
│   └── relu.cpp           # Ascend C 核函数（CopyIn → Compute → CopyOut，双缓冲）
└── scripts/               # 辅助脚本与验证脚本
    ├── check_env.sh       # 开发/验证环境检查
    └── test_relu.py       # 算子正确性验证（torch + torch_npu）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（Ubuntu / CentOS 等） |
| CANN 版本 | 8.x（支持 `npu_op_*` 算子工程构建体系） |
| 硬件 | Ascend 910B（`ascend910b`）/ Ascend 310P（`ascend310p`）；其他型号见第 7 节 |
| 工具链 | CMake ≥ 3.19、GCC、Python3 |
| 验证环境 | numpy、torch、torch_npu（运行 `scripts/test_relu.py` 需要） |

## 4. 编译与部署

### 4.1 编译

```bash
# 加载 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 默认构建目标 ascend910b
bash build.sh
# 或指定目标型号
bash build.sh -s ascend310p
```

构建成功后在构建目录生成算子安装包：

```
build/custom_opp_<os>_<arch>.run     # 例如 custom_opp_ubuntu_x86_64.run
```

### 4.2 部署

```bash
./build/custom_opp_*.run                        # 默认安装到 $ASCEND_OPP_PATH/vendors/customize
./build/custom_opp_*.run --install-path=<path>  # 安装到自定义路径
```

指定自定义路径安装后，运行验证脚本前需先加载算子包环境：

```bash
source <path>/vendors/customize/bin/set_env.bash
```

## 5. 验证方法

```bash
# 1.（可选）环境检查
bash scripts/check_env.sh

# 2. 正确性验证
python scripts/test_relu.py
```

`test_relu.py` 的流程：

1. 在 NPU 上生成随机 4 维 float16 数据（`[-1, 1]` 均匀分布，含负值）；
2. 通过 `torch.ops.atb.relu(x)` 调用本自定义算子（atb 命名空间下算子名为注册名小写）；
3. 将结果搬回 Host，与参考实现 `torch.relu(x)` 逐元素比对。

全部 shape 比对一致（最大绝对误差为 0）时输出 `ALL PASS`；任一 shape 不一致输出 `FAIL` 并以非零状态码退出。

## 6. Tiling 与实现说明

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| BLOCK_DIM | 8 | 参与计算的 AICore 核数（Host 侧 `SetBlockDim`） |
| TILE_NUM | 8 | 每个核上数据分块个数 |
| BUFFER_NUM | 2 | 双缓冲（每个队列缓存 2 个 tensor） |
| blockLength | totalLength / 8 | 每个核处理的数据长度 |
| tileLength | blockLength / 8 / 2 | 单个 tile 长度（元素个数） |

Kernel 侧按 `CopyIn → Compute → CopyOut` 循环处理：`DataCopy` 将数据分 tile 在 GM 与 UB 之间搬运，VEC 指令 `Relu` 完成逐元素 `max(0, x)`；双缓冲使搬运与计算流水线并行。

**输入约束**：4 维 shape 的元素总数 `totalLength = N4 × N3 × N2 × N1` 必须是 128（= 8 核 × 8 tile × 2 双缓冲）的整数倍，即 float16 下 256B 对齐，以保证每个 tile 长度为 16 个 float16 元素（32B）的整数倍，满足 Vector 搬运与计算的硬件对齐要求。不满足时 Tiling 阶段返回失败。

## 7. 注意事项

- `op_host/relu_tiling.h` 中 TilingData 的字段布局必须与 Kernel 侧读取保持一致，修改字段时 Host / Kernel 需同步调整。
- 算子包默认安装到 `vendors/customize` 目录，重复安装会覆盖同名算子。
- 如需支持其他 AI 处理器型号：在 `op_host/relu.cpp` 中追加 `this->AICore().AddConfig("<型号>")`，并通过 `bash build.sh -s <型号>` 指定构建目标。
- 本工程的 Kernel 编译依赖 `op_host/relu_tiling.h`（相对路径引用），请勿移动两个目录的相对位置。
