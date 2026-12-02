# AddCustom 自定义算子工程

基于 Ascend C 编程框架实现的逐元素加法自定义算子：`z = x + y`。

## 算子规格

| 项目 | 说明 |
|---|---|
| 算子名称 | add_custom（AddCustom） |
| 功能 | 对两个输入张量 x、y 执行逐元素加法，输出 z |
| Shape | 2D [N2, N1] |
| 数据类型 | float16（fp16） |
| 数据格式 | ND |
| 目标平台 | AI Core（默认 ascend910b，可按需修改） |

## 工程结构

```
.
├── CMakeLists.txt          # 顶层：声明算子包、配置构建目标
├── build.sh                # 一键编译打包脚本
├── add_custom.cpp          # 单文件版核函数（TQue 队列写法，供参考）
├── op_host/
│   ├── CMakeLists.txt      # Host 侧构建：生成 aclnn 调用代码、编译 Tiling 库
│   └── add_custom.cpp      # 算子原型注册（OpDef）、InferShape/InferDataType、TilingFunc
└── op_kernel/
    ├── CMakeLists.txt      # Kernel 侧构建
    ├── add_custom.cpp      # 核函数实现（双缓冲流水：搬入→Add→搬出）
    └── add_custom_tiling.h # 共享 Tiling 数据结构（Host/Kernel 共用）
```

## 环境要求

- CANN 软件包（含 Ascend C 编程框架），并已执行 `source ${CANN_PATH}/set_env.sh`
- CMake ≥ 3.19、GCC/G++ ≥ 7.5、Python3
- 昇腾 AI 处理器（默认配置 ascend910b）

## 编译

```bash
cd <工程根目录>
./build.sh
```

编译成功后在 `build_out/` 目录生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

> 注意：`build.sh` 中的 `-DASCEND_COMPUTE_UNIT=ascend910b`、`op_host/add_custom.cpp` 中的
> `AddConfig("ascend910b")`、顶层 `CMakeLists.txt` 中的默认构建目标，三者需保持一致；
> 如目标平台不同，请同步修改这三处。

## 部署

```bash
./build_out/custom_opp_*.run
```

安装后算子库与头文件部署至 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        # 单算子API头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数（Kernel）二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

设置单算子 API 动态库搜索路径：

```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 调用方式（aclnn 单算子 API）

```cpp
#include "aclnn_add_custom.h"

// 1. 计算 workspace 大小并获取执行器
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor);

// 2. 执行算子
aclnnAddCustom(workspace, workspaceSize, executor, stream);
```

## 调用约束

核函数采用静态分块设计，输入总元素数 `N2 × N1` 需满足：

```
totalLength = NUM_BLOCKS × TILE_NUM × BUFFER_NUM × STATIC_TILE_LENGTH
            = 8 × 8 × 2 × 128
            = 16384
```

例如 shape `[8, 2048]`。若需支持任意 shape，需将 Tiling 改为动态分块。
