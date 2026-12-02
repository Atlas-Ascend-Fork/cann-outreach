# atanh 算子（AscendC）

基于 AscendC 框架开发的 `atanh`（反双曲正切）自定义算子工程。

## 一、算子功能

对输入张量逐元素计算反双曲正切：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项目 | 说明 |
|------|------|
| 算子名称 | `atanh` |
| 输入 | 1 个：`x`，float16，ND 格式，4 维形状 `[N4, N3, N2, N1]` |
| 输出 | 1 个：`y`，float16，与输入同形状、同格式 |
| 定义域 | `\|x\| < 1` |
| 实现方式 | Kernel 侧将 float16 转 float32 后，用 `Ln`、`Add`、`Sub`、`Mul` 等矢量指令组合实现，双缓冲（Double Buffer）流水 |

## 二、适用环境

- 硬件：Atlas 训练/推理系列（如 Atlas 300I/300T、Atlas A2 等，支持 AscendC 的昇腾 AI 处理器）
- 软件：CANN Toolkit（配套 AscendC 开发框架）、CMake ≥ 3.16、GCC、Python 3（用于辅助脚本）
- 操作系统：Linux（aarch64/x86_64 均可）

## 三、目录结构

```
atanh/
├── op_host/               # Host 侧实现
│   ├── atanh.cpp          # 算子注册、形状推导、数据类型推导、Tiling 计算
│   └── atanh_tiling.h     # TilingData 结构定义
├── op_kernel/             # Kernel 侧实现
│   └── atanh.cpp          # AscendC kernel（CopyIn -> Compute -> CopyOut 流水）
├── scripts/               # 辅助与验证脚本
│   ├── gen_input_data.py  # 生成 float16 输入数据 input_x.bin
│   ├── verify_result.py   # 与 NumPy 参考结果逐元素对比
│   └── run_test.sh        # 端到端验证入口
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md              # 本文件
```

## 四、编译命令

在装有 CANN Toolkit 的 Linux 环境下执行：

```bash
cd atanh
bash build.sh
```

`build.sh` 会：

1. 加载 CANN 环境变量（`set_env.sh` 或已配置的 `ASCEND_HOME_PATH`）；
2. 通过 CMake 编译 Host 侧，生成 `build_out/libatanh_host.so`；
3. 归集 Kernel 侧源文件到 `build_out/`，便于后续集成或打包。

若 CANN 未安装在默认路径 `/usr/local/Ascend/ascend-toolkit`，请先设置：

```bash
export ASCEND_HOME_PATH=/your/path/to/ascend-toolkit/latest
```

## 五、验证方法

测试与验证脚本统一位于 `scripts/`，不另建 test/ 目录。

1. 生成输入数据与 NumPy 参考结果：

   ```bash
   bash scripts/run_test.sh ./run_out 4,3,2,2
   ```

2. 使用 CANN 测试框架（如 `msopst`）或自行编写的 main 程序执行 `atanh` 算子，
   将算子实际输出保存为 `./run_out/output_y.bin`（float16 二进制）。

3. 重新运行上述脚本，或直接执行对比：

   ```bash
   python3 scripts/verify_result.py \
       --input ./run_out/input_x.bin \
       --output ./run_out/output_y.bin \
       --shape 4,3,2,2
   ```

   脚本将算子输出与 `np.arctanh(x)` 在 float16 容差（atol=1e-3, rtol=1e-3）内
   逐元素对比，全部通过输出 `[PASS]`，否则输出 `[FAIL]` 及最大误差信息。

## 六、注意事项

- 输入数据必须满足 `|x| < 1`（脚本生成时已限制在 (-0.98, 0.98)）。
- 本工程为纯交付源码结构，不含编译产物、缓存与日志文件。
