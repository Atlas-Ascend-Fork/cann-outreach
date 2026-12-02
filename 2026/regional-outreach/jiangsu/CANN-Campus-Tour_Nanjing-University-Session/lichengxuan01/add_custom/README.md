# add_custom Ascend C 算子

## 功能

本工程实现二维 `float16`、`ND` 格式的逐元素加法：

```text
z[i, j] = x[i, j] + y[i, j]
```

输入 `x`、`y` 与输出 `z` 的形状相同，例如 `[N2, N1]`。Kernel 按元素总数进行多核切分，并在单个核内使用 `TPipe`、`TQue` 和双缓冲完成全局内存与 Unified Buffer 之间的流水搬运。

## 环境要求

- 安装与目标硬件匹配的 CANN Toolkit，并已执行 `set_env.sh`
- 支持 Ascend C 的 Ascend 硬件
- Linux 构建环境、CMake 3.16 或更高版本
- 工程默认注册 `ascend910b`；其他芯片型号需同步修改 `op_host/add_custom.cpp` 和构建环境

## 工程结构

```text
add_custom/
├── op_host/
│   ├── CMakeLists.txt
│   └── add_custom.cpp
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── add_custom.cpp
│   └── add_custom_tiling.h
├── scripts/
│   └── verify_project.py
├── build.sh
├── CMakeLists.txt
└── README.md
```

## 编译

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd add_custom
bash build.sh
```

构建入口调用 CMake，并分别构建 Kernel 与 Host 侧目标。具体 CANN 组件路径由已激活的 Toolkit 环境提供。

## 验证

课程题目只要求生成完整工程，不要求在本机编译或执行算子。提交前可运行静态结构检查：

```bash
python3 scripts/verify_project.py .
```

脚本检查工程根目录是否只含规定的六项、禁止目录是否不存在、Host/Kernel 关键文件是否齐全，以及算子注册、数据类型、数据格式和 AIV 核函数入口是否符合本题要求。

在具备昇腾设备的环境中，应使用与 CANN 版本对应的 ACL 或 aclnn 调用方式，分配形状相同的 `float16` 输入 `x`、`y`，执行 `add_custom`，并核对输出 `z` 与参考结果 `x + y` 一致。
