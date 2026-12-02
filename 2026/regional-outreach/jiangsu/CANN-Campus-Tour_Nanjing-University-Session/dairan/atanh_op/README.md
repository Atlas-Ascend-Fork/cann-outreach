# atanh 算子（AscendC 自定义算子）

## 1. 算子功能

- **算子名称**：atanh（CANN 注册名为 `MyAtanh`，避免与 CANN 内置 atanh 算子重名，如环境无冲突可改为 `Atanh`）
- **功能描述**：逐元素双曲正切反函数算子，计算公式

  ```
  y = atanh(x) = 0.5 * ln((1 + x) / (1 - x)) = 0.5 * (ln(1 + x) - ln(1 - x))
  ```

- **输入**：`x`，1 个输入，`float16`，4 维 ND 形状 `[N4, N3, N2, N1]`
- **输出**：`y`，1 个输出，`float16`，shape 与输入一致（ND 格式）
- **定义域**：`x ∈ (-1, 1)`
- **并行策略**：Host 侧 Tiling 按 `BLOCK_SIZE`（8192 个元素）将数据划分为 block，
  均分到各 AICore（每核连续 `blockNum` 个 block）；Kernel 侧以 `VECTOR_SIZE`（4096 个元素）
  为粒度执行 `CopyIn → 向量计算（Add/Sub/Log/Mul）→ CopyOut`。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend NPU（Ascend 910 系列，`-mcpu da_98`） |
| CANN | 8.x（含 AscendC、`register/ops.h`、`tiling_api`） |
| Python | 3.7+ |
| 依赖库 | numpy、torch、torch_npu（与 CANN 版本匹配） |
| 环境变量 | 已执行 `source $ASCEND_HOME_PATH/set_env.sh` |

## 3. 工程结构

```
atanh_op/
├── CMakeLists.txt            # 构建配置（顶层）
├── build.sh                  # 构建入口脚本
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # Host 侧构建配置
│   ├── atanh.h               # TilingData/TilingGet 定义、Host 函数声明
│   ├── atanh_def.cpp         # 算子注册（REGISTER_OP）
│   ├── atanh_infershape.cpp  # Shape 推断（输出 shape 与输入一致）
│   ├── atanh_tiling.h        # Tiling 常量（BLOCK_SIZE / VECTOR_SIZE）
│   ├── atanh_tiling.cpp      # Tiling 计算（block 划分、核数均分）
│   └── proto/
│       └── atanh.proto       # 算子 proto 定义（MyAtanh：1 输入 1 输出）
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # Kernel 侧构建配置（npu-compile）
│   └── atanh_kernel.cpp      # Kernel 实现（入口 my_atanh + 向量计算）
└── scripts/                  # 辅助脚本 / 验证脚本
    ├── gen_atanh_data.py     # 生成 float16 4 维 ND 测试数据与 numpy 参考输出
    └── test_atanh.py         # 精度验证脚本（调用算子并与 np.arctanh 对比）
```

## 4. 编译命令

```bash
# 1. 加载 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 执行构建（构建入口，自动 cmake + make）
cd atanh_op
./build.sh
```

也可显式指定 CANN 路径或手动执行 cmake：

```bash
CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh

# 或
cmake -B build -S . -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```

**构建产物**（位于 `build/output/`）：

- `MyAtanh_op_host.so`：Host 侧算子库（算子注册、InferShape、Tiling）
- `atanh_kernel.o`：Kernel 侧编译产物

## 5. 验证方法

```bash
# 1. 生成测试数据（float16，4 维 ND [2, 4, 4, 8]，元素总数为 16 的整数倍）
python3 scripts/gen_atanh_data.py

# 2. 执行精度验证（调用自定义算子，与 numpy 参考实现 np.arctanh 对比）
python3 scripts/test_atanh.py
```

**通过标准**：输出与参考输出满足
`np.allclose(rtol=1e-2, atol=1e-2)`，脚本打印 `验证结果: PASS` 即验证通过。

## 6. 注意事项

1. **元素总数对齐**：float16 向量计算要求每次处理的元素个数为 16 的整数倍，
   测试/使用数据请保证输入元素总数为 16 的整数倍（如 `[2, 4, 4, 8]` 共 256 个元素）。
2. **定义域**：`atanh` 的定义域为 `(-1, 1)`，输入值请避免取到 ±1 及越界值，
   否则计算结果发散（±inf）。
3. **注册名**：proto 中注册名为 `MyAtanh`，验证脚本中通过 `torch.ops.npu.my_atanh` 调用；
   若注册名有调整，请同步修改验证脚本中的算子调用名。
4. **部署**：验证前需将 `build/output/` 中的 Host 库与 Kernel 产物部署到 CANN
   算子库目录（按 CANN 版本对应的 ops 目录），并确保 CANN 环境变量已加载。
