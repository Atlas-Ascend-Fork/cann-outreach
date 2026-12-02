# add_custom 自定义算子（Ascend C）

使用 Ascend C 编程语言实现的逐元素加法算子 **z = x + y**。

## 1. 算子规格

| 项目 | 说明 |
|------|------|
| 算子名称 | add_custom（OpType：`AddCustom`，核函数名：`add_custom`） |
| 功能描述 | 对两个输入张量 x、y 执行逐元素加法，返回结果张量 z |
| 数学公式 | z = x + y |
| 输入 | x、y：float16，ND 格式，2 维 shape [N2, N1] |
| 输出 | z：float16，ND 格式，shape 与输入一致 |
| 开发框架 | Ascend C（CANN 8.0.x 自定义算子工程） |
| 目标型号 | Ascend 910B（ascend910b，其他型号见第 6 节） |

## 2. 目录结构

```
add_custom
├── CMakeLists.txt              // 算子工程的CMakeLists.txt
├── CMakePresets.json           // 编译配置项（ASCEND_COMPUTE_UNIT、CANN路径等）
├── build_and_install.sh        // 编译 + 打包 + 安装 入口脚本
├── add_custom.json             // 算子原型定义（可用 msopgen 重新生成工程）
├── op_host                     // host侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp          // 算子原型注册、shape推导、数据类型推导、Tiling实现
│   └── add_custom_tiling.h     // TilingData 定义
├── op_kernel                   // kernel侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp          // Ascend C 核函数（算子核心实现）
└── test
    ├── AddCustom_case.json     // msopst ST 测试用例定义
    ├── run_st_test.sh          // ST 测试运行脚本
    ├── create_onnx.py          // 生成 ONNX 测试模型
    └── gen_data.py             // 生成测试数据 x.bin / y.bin / z.bin(golden)
```

## 3. 环境要求

- Linux（x86_64 / aarch64）+ 昇腾 NPU（驱动、固件已安装）
- CANN 8.0.x 软件包（toolkit 已安装）
- 用 `npu-smi info` 确认 NPU 及具体型号（如 Ascend910B）

## 4. 编译与安装

在昇腾环境下，进入工程根目录执行：

```bash
bash build_and_install.sh
```

脚本流程：

1. 读取 `ASCEND_HOME_PATH`（未设置时默认 `/usr/local/Ascend/cann` 并 source 其 `setenv.bash`）；
2. 自动把 `CMakePresets.json` 中的 CANN 路径替换为实际安装路径；
3. `cmake -S . -B build_out --preset=default` 配置；
4. `cmake --build build_out --target binary` 编译 host 库与 kernel；
5. `cmake --build build_out --target package` 打包生成 `build_out/custom_opp_<os>_<arch>.run`；
6. 自动执行 `.run` 安装包，算子部署到 OPP 算子库 `vendors/customize` 目录。

如需指定其他型号安装路径，可手动执行：

```bash
cd build_out
./custom_opp_<os>_<arch>.run --install-path=<path>
# 使用前需：source <path>/vendors/customize/bin/set_env.bash
```

## 5. 运行验证

### 方式一：msopst ST 测试（推荐）

```bash
bash test/run_st_test.sh
```

- 自动设置 `DDK_PATH` / `NPU_HOST_LIB`，用 `msopst` 生成并执行 ST 用例
  （shape [8, 2048]，float16，ND，均匀分布数据）；
- 结果报告输出到 `test/st_out/st_report.json`，屏幕打印 success/failed 统计；
- 如型号不同，用环境变量覆盖：`SOC_VERSION=ascend310p3 bash test/run_st_test.sh`。

### 方式二：ONNX + ATC 推理

```bash
python3 test/gen_data.py ./data          # 生成 x.bin / y.bin / z.bin
python3 test/create_onnx.py              # 生成 add_custom.onnx
atc --model=add_custom.onnx --framework=5 \
    --output=add_custom_model --soc_version=ascend910b
```

然后用 ACL 推理程序加载 `add_custom_model`，输入 `x.bin`、`y.bin`，
输出与 `z.bin`（golden）比对即可。

## 6. 更换目标 AI 处理器型号

需同步修改两处：

1. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig("ascend910b");`
2. `CMakePresets.json` 中 `"ASCEND_COMPUTE_UNIT"` 的 `value`

型号以 `npu-smi info` 查询结果为准（如 ascend910b、ascend310p3 等）。

## 7. 实现说明

- **编程范式**：矢量编程范式，三级流水（CopyIn → Compute → CopyOut）+ 双缓冲：
  `GM --DataCopy--> UB(VECIN) --AscendC::Add--> UB(VECOUT) --DataCopy--> GM`；
- **Tiling**：host 侧 `TilingFunc` 计算总元素数 `totalLength`，并自适应确定分块数
  `tileNum`（默认 8 块，按数据量整除性逐步降到 1），kernel 侧按
  `blockLength = totalLength / GetBlockNum()`、`tileLength = blockLength / tileNum / 2` 切块流水计算；
  当前 `SetBlockDim(1)` 使用单核执行；
- **约束**：
  - x 与 y 的 shape 必须一致（输出 shape = 输入 shape）；
  - 总元素数需能被 2 整除（2 维 float16 张量在常规 shape 下天然满足），
    否则 Tiling 阶段返回 `GRAPH_FAILED`；
  - 数据类型仅支持 float16、格式仅支持 ND（与算子注册一致）。

## 8. 参考

- CANN《Ascend C 自定义算子开发指南》（端到端算子开发流程）
- 昇腾 CANN 社区 recipe 仓：`ops/ascendc/src/add_custom`（本工程基于该官方样例适配）
