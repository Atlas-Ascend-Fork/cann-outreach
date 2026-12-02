# add_custom 自定义算子工程

基于 **Ascend C** 编程语言开发的自定义算子 **add_custom**：对两个输入张量 `x`、`y` 执行**逐元素加法**，返回结果张量 `z`，即 `z = x + y`。

## 1. 算子功能与规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 / OpType | `add_custom` / `AddCustom` |
| 数学公式 | `z = x + y`（逐元素） |
| 输入 | `x`、`y`：必填（REQUIRED），shape 相同 |
| 输出 | `z`：与 `x` 同 shape、同 dtype |
| Shape | 2 维（如 `[N2, N1]`）；元素总数需为 64 的倍数（= 启动核数 8 × 每核分块数 8） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 目标平台 | Ascend 910B（可按需修改为其他系列，见第 6 节） |

## 2. 适用环境

- **操作系统**：Linux（x86_64 或 aarch64）。CANN 的算子编译与运行均需在 Linux 上执行，Windows 开发机请通过 WSL / 远程 Linux 环境构建。
- **CANN**：8.0.x 及以上（提供 Ascend C 编程框架与 `npu_op_*` CMake 接口）。
- **AI 处理器**：Ascend 910B（Atlas A2 系列）。
- **工具链**：CMake ≥ 3.19、GCC（随 CANN 提供）、Python 3（仅验证脚本需要，`pip install numpy`）。

## 3. 工程结构

```text
add_custom
├── op_host                      # Host 侧实现
│   ├── add_custom.cpp           #   算子原型注册 + shape/dtype 推导 + Host 侧 Tiling 实现
│   ├── add_custom_tiling.h      #   Host 侧 TilingData 定义与注册（BEGIN_TILING_DATA_DEF）
│   └── CMakeLists.txt           #   Host 侧构建（aclnn 代码生成 + tiling 库）
├── op_kernel                    # Kernel 侧实现
│   ├── add_custom.cpp           #   核函数实现（MTE2 搬运 → Vector 计算 → MTE3 写回，双缓冲流水）
│   ├── add_custom_tiling.h      #   共享 Tiling 数据结构（Host / Kernel 共用）
│   └── CMakeLists.txt           #   Kernel 侧构建
├── scripts                      # 辅助脚本与验证脚本
│   ├── generate_test_data.py    #   生成 .npz 测试数据（x、y 及参考结果 z_ref = x + y）
│   ├── verify_add_custom/       #   基于 aclnn 接口的功能验证程序
│   │   ├── verify.cpp
│   │   ├── npy.hpp              #     最小 .npz/.npy 读取工具（无第三方依赖）
│   │   └── CMakeLists.txt
│   └── run_verify.sh            #   验证入口（数据生成 → 编译验证程序 → 运行比对）
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 顶层构建配置（算子包声明）
└── README.md
```

## 4. 编译命令

```bash
cd add_custom
./build.sh                 # 默认目标 ascend910b
./build.sh -s ascend910    # 指定其他处理器系列
./build.sh -c              # 清理 build 目录
```

`build.sh` 会自动定位并 source CANN 的 `set_env.bash`（优先使用 `$ASCEND_HOME_PATH`，其次常见默认安装路径）。
编译成功后，`build/` 目录下生成自解压算子安装包（形如 `*_opp_<soc>*.run`，可用 `ls build/*.run` 查看）。

## 5. 安装与验证方法

### 5.1 安装算子包

```bash
cd build
./<package>.run --install-path=${HOME}/
source ${HOME}/vendors/customize/bin/set_env.bash
```

安装后目录布局：`${HOME}/vendors/customize/{opapi,opbase,opproto,include,bin}`。

### 5.2 一键验证

```bash
bash scripts/run_verify.sh                 # 默认 shape [4, 2048]，device 0
bash scripts/run_verify.sh "8,1024"        # 指定 2 维 shape
bash scripts/run_verify.sh "4,2048" 1      # 指定 deviceId
```

脚本流程：

1. `generate_test_data.py` 生成随机 FP16 数据 `x`、`y` 及参考结果 `z_ref = x + y`（`.npz`）；
2. 编译 `scripts/verify_add_custom/verify.cpp`（调用 `aclnnAddCustom` 单算子接口）；
3. 在设备上执行算子，将输出 `z` 拷回主机，与 `z_ref` 逐元素比对；
4. 打印最大绝对差与不一致数量，全部通过时输出 `PASS`。

### 5.3 手动分步验证

```bash
# 1. 生成数据
python3 scripts/generate_test_data.py --shape "4,2048" --out-dir data

# 2. 编译验证程序（需先完成安装并 source vendor 环境）
cmake -S scripts/verify_add_custom -B scripts/verify_add_custom/build
cmake --build scripts/verify_add_custom/build --parallel 8

# 3. 运行
scripts/verify_add_custom/build/verify_add_custom data/add_custom_test_4_2048.npz 0
```

> 说明：`verify.cpp` 中的 `aclnnAddCustom` / `aclnnAddCustomGetWorkspace` 签名按 CANN 8.x 生成器对 ND 自定义算子的常见风格编写（`uint64_t totalLength`）。若你的 CANN 版本生成的 `aclnn_add_custom.h` 签名不同（如带 shape 指针参数），请按安装后 `include` 目录中的头文件调整这两处调用。

### 5.4 验证 shape 约束

核函数固定启动 8 个 AI Core、每核 8 个分块，因此张量元素总数必须能被 64 整除。常用 2 维 shape 示例：`[4, 2048]`、`[8, 1024]`、`[16, 512]`、`[64, 128]`。Host 侧 Tiling 对不满足约束的 shape 会直接报错（`GRAPH_FAILED`）并给出提示。

## 6. 实现说明

- **Host 侧**（`op_host/add_custom.cpp`）：`TilingFunc` 读取输入 shape 的元素总数，校验整除性后写入 TilingData（`totalLength` / `tileNum` / `tileLength`）并设置启动核数；`InferShape` / `InferDataType` 保证图模式下输出跟随输入 `x`；`AddCustom` 类完成算子原型注册（输入 `x`、`y`，输出 `z`，均 FP16/ND），并通过 `AICore().SetTiling(...).AddConfig("ascend910b")` 关联 Tiling 与目标芯片。
- **Kernel 侧**（`op_kernel/add_custom.cpp`）：使用 `LocalMemAllocator` 申请双缓冲 UB 内存，`MTE2` 搬运 `x`/`y` 分块入 UB，Vector 单元执行 `AscendC::Add`，`MTE3` 写回 `z`；以 `SetFlag` / `WaitFlag` 硬事件标志维持「搬运—计算—写回」三流流水，避免 UB 缓冲读写冲突，末尾 `PipeBarrier` 保证全部完成。
- **Tiling 数据**：`op_kernel/add_custom_tiling.h` 定义纯 C 结构体供两侧共用；`op_host/add_custom_tiling.h` 用 `BEGIN_TILING_DATA_DEF` / `REGISTER_TILING_DATA_CLASS` 宏注册到算子框架，由框架负责分配与序列化。
- **改目标芯片**：同步修改 `op_host/add_custom.cpp` 的 `AddConfig("ascend910b")` 与根 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES`（或 `./build.sh -s <series>`）即可。

## 7. 常见问题

| 现象 | 处理 |
| --- | --- |
| cmake 报 `ASC_HOME_PATH is not set` | 未加载 CANN 环境；直接用 `./build.sh`，或先 `source /usr/local/Ascend/ascend-toolkit/set_env.bash` |
| 编译期报错指向芯片系列 | `AddConfig(...)` 与 `ASCEND_SOC_SERIES` 必须指向同一处理器系列 |
| 运行时报 Tiling 失败 | 检查 shape 元素总数是否为 64 的倍数 |
| `verify` 链接失败 | 确认已安装算子包并 source vendor 环境；`ASCEND_HOME_PATH` 指向 CANN 安装目录 |
| aclnn 接口签名不匹配 | 按安装后 `include/aclnn/aclnn_add_custom.h` 调整 `verify.cpp` 中两处调用 |
