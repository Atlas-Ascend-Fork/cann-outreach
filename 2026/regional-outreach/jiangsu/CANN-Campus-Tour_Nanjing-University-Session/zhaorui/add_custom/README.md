# add_custom Ascend C 算子

本工程实现课程任务一：

- 算子名：`add_custom`
- 功能：`z = x + y`，逐元素加法
- 输入：`x`、`y`
- 输出：`z`
- Shape：二维 `[N2, N1]`
- 数据类型：`float16`
- 数据格式：`ND`
- 框架：Ascend C

## 目录结构

```text
add_custom/
├── CMakeLists.txt
├── build.sh
├── README.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── add_custom_def.cpp
│   ├── add_custom_infershape.cpp
│   └── add_custom_tiling.cpp
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── add_custom.cpp
│   ├── add_custom.h
│   ├── add_custom_tiling_data.h
│   └── add_custom_tiling_key.h
└── scripts/
    └── build_and_install.sh
```

## 实现说明

`op_kernel/add_custom.h` 使用 `TPipe`、`TQue` 和双缓冲组织
`CopyIn -> Compute -> CopyOut` 流水线。总元素数按 AIV 核数切分，余数
分摊到前若干核；单核内部再按固定 tile 长度切分，并处理最后一个尾块。
设备侧使用 `AscendC::Add` 完成 `z = x + y`。

`op_host/add_custom_tiling.cpp` 校验输入为二维且形状一致，计算
`N2 * N1` 后写入 tiling 参数。Host 侧将输出 shape 和 dtype 推导为与输入
`x` 一致。

## 编译环境

需要在安装了 CANN 的 Linux 环境执行。默认目标芯片为 `ascend910b`；
如果课程环境使用其他 SoC，请同步修改：

- `op_host/add_custom_def.cpp` 中的 `AddConfig(...)`
- 编译时的 `SOC_VERSION`

先加载 CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

如果课程环境使用新的 CANN 目录布局，也可以直接设置：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
```

## 编译命令

```bash
cd add_custom
bash build.sh
```

指定线程数和 SoC：

```bash
THREADS=8 SOC_VERSION=ascend910b bash build.sh
```

编译成功后会生成：

```text
build/op_kernel/ascendc_kernels/binary/ascend910b/*.o
build/custom_opp_add_custom_*.run
```

## 安装算子包

```bash
bash build/custom_opp_add_custom_*.run \
    --install-path="${ASCEND_HOME_PATH}/opp"
```

也可以执行：

```bash
bash scripts/build_and_install.sh
```

## 提交前检查

提交 PR 时只保留本工程的必需文件，不要提交 `build/`、`.run`、日志、
缓存或额外的设计文档。建议在课程仓库中使用以下命令精确添加：

```bash
git add <你的专属目录>/add_custom/
git status
```

本工程在 Windows 开发机上无法完成 Ascend C 编译，编译和运行结果需要以
课程提供的 CANN/NPU Linux 环境为准。
