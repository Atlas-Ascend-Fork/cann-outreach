# add_custom 算子

基于 Ascend C 开发的自定义逐元素加法算子，算子名称 `add_custom`。

## 1. 算子功能

- 数学公式：`z = x + y`
- 输入：`x`、`y`，均为二维张量，shape 为 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- 输出：`z`，shape / dtype / format 与输入一致
- 实现要点：
  - Host 侧完成 Tiling（展平二维 shape 得到总元素数、按 AIV 核数切分、设置单次搬运长度）、Shape 与 DataType 推导、算子原型注册；
  - Kernel 侧采用双缓冲流水线 `CopyIn -> Compute -> CopyOut`，调用 `AscendC::Add` 完成 float16 矢量加法；
  - 数据按连续一维方式处理，各核负责一段连续区间，末块自动处理不足一个 tile 的尾部数据。

## 2. 适用环境

- 硬件：Atlas A2 / A3 系列等支持 Ascend C 的昇腾 AI 处理器（默认配置为 `ascend910b`，请按实际型号调整 Host 侧 `AddConfig`）。
- 软件：CANN 8.x 开发套件（含 Ascend C 编译工具链与 `npu_op_*` 算子工程构建扩展）、CMake ≥ 3.14、GCC、Python 3（验证脚本依赖 `numpy`）。
- 环境变量：需能加载 CANN 环境，例如 `source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash`。

## 3. 工程结构

```
add_custom/
├── CMakeLists.txt          # 顶层构建配置
├── build.sh                # 构建入口脚本
├── README.md               # 本说明文档
├── op_host/                # Host 侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp      # TilingFunc、InferShape、InferDataType、OP_ADD 注册
│   └── add_custom_tiling.h # TilingData 定义与注册
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp      # KernelAdd 类与核函数入口
└── scripts/                # 辅助与验证脚本
    ├── gen_data.py         # 生成 float16 输入与 golden 数据
    └── verify_result.py    # 比对算子输出与 golden
```

## 4. 编译命令

在工程根目录执行：

```bash
# 自动探测 CANN 路径（ASCEND_HOME_PATH / ASCEND_CANN_PACKAGE_PATH / 默认路径）
bash build.sh

# 或显式指定 CANN 路径与芯片型号
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建成功后在 `build_out/` 生成 OPP 安装包，安装并加载环境：

```bash
./build_out/custom_opp_*.run
source /usr/local/Ascend/cann/vendors/customize/bin/set_env.bash
```

安装后框架会生成 `aclnnAddCustomGetWorkspaceSize` 与 `aclnnAddCustom` 两个调用接口（头文件位于 `op_api/include/aclnn_add_custom.h`）。

> 说明：`build_out/` 为编译产物目录，由 `build.sh` 自动生成，不属于交付源码。

## 5. 验证方法

1. 生成测试数据（二维 shape，例如 `[4, 8]`）：

   ```bash
   python3 scripts/gen_data.py --shape 4 8 --out-dir ./data
   ```

   生成 `data/input_x.bin`、`data/input_y.bin`、`data/golden_z.bin`，均为小端 float16 二进制文件，按行优先连续存放。

2. 使用 `aclnnAddCustom` 接口编写调用程序，读取 `input_x.bin` / `input_y.bin` 作为输入，将输出 `z` 写为 `data/output_z.bin`（float16 二进制）。

3. 执行精度比对：

   ```bash
   python3 scripts/verify_result.py \
       --golden ./data/golden_z.bin \
       --output ./data/output_z.bin
   ```

   全部元素一致时输出 `[PASS]`，并打印最大绝对误差；否则输出 `[FAIL]` 且脚本退出码为 1。
