# atanh 算子（AscendC 自定义算子工程）

## 1. 算子功能

本工程实现了基于 AscendC 框架的反双曲正切算子 `atanh`，对输入张量逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- **输入**：`x`，float16，4 维张量 `[N4, N3, N2, N1]`，数据格式 ND。
- **输出**：`y`，float16，形状与输入相同的 4 维张量，数据格式 ND。
- 内部计算使用 float32 中间精度，计算完成后回转 float16，保证精度。

## 2. 适用环境

- 硬件：支持 AscendC 的昇腾 AI 处理器（如 Atlas 300/800 系列 Ascend 310/910 等）。
- 软件：CANN Toolkit（AscendC 版本，含 `toolchain/scripts/cmake/ascend.cmake`）。
- 操作系统：Linux（aarch64 / x86_64 均可）。
- 环境变量：需已安装 CANN 并设置 `ASCEND_CANN_PACKAGE_PATH`（未设置时默认取 `/usr/local/Ascend/ascend-toolkit/latest`）。

## 3. 工程目录

```
atanh_custom/
├── build.sh              # 构建入口
├── CMakeLists.txt        # 顶层构建配置
├── README.md             # 本说明
├── op_host/              # Host 侧实现与 tiling
│   ├── atanh.cpp         # 算子注册、shape 推导、tiling 计算
│   └── atanh_tiling.h    # TilingData 定义
├── op_kernel/            # Kernel 侧实现
│   └── atanh.cpp         # AiCore Kernel
└── scripts/              # 辅助与验证脚本
    ├── gen_data.py       # 生成随机输入数据
    └── verify_atanh.py   # 对比算子输出与 numpy 参考结果
```

## 4. 编译命令

```bash
cd atanh_custom
chmod +x build.sh
./build.sh          # 编译并安装到 build_out/
./build.sh clean    # 清理构建产物
```

如需指定 CANN 路径：

```bash
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
./build.sh
```

编译产物位于 `build_out/`，其中 Host 侧动态库与 Kernel 侧产物按
`op_impl/built-in/ai_core/tbe/...` 目录结构安装，`include/` 下为 tiling 头文件。

## 5. 验证方法

本工程提供两个验证脚本（均运行于 Linux + Python 3 环境）：

1. **生成测试数据**：

   ```bash
   python3 scripts/gen_data.py
   ```

   默认按 shape `[4, 8, 16, 16]` 生成 float16 输入 `scripts/input_x.bin`
   （取值范围 `(-0.95, 0.95)`，避免 `|x| -> 1` 时数值发散），
   可用 `--shape N4 N3 N2 N1` 指定其他 4 维 shape。

2. **参考结果对比**：

   ```bash
   python3 scripts/verify_atanh.py scripts/input_x.bin --shape 4 8 16 16
   ```

   脚本用 numpy 按 `0.5 * ln((1+x)/(1-x))` 计算 float16 精度的参考输出，
   与实际执行算子得到的输出文件（`--out` 指定，默认 `output_y.bin`）逐元素比较，
   全部元素相对误差满足阈值则输出 PASS。

在真实环境中（具备昇腾设备与 CANN 运行时）时，可配合算子调用框架/Acl 推理
接口加载编译产物执行算子，得到 `output_y.bin` 后用 `verify_atanh.py` 校验。

## 6. 说明

- 输入 shape 固定按 4 维处理，tiling 中将元素总数拆分到多个 AI Core 并行计算，
  尾块由最后一核单独处理。
- 输入数据应满足 `|x| < 1`，否则结果无定义（与数学定义一致）。
