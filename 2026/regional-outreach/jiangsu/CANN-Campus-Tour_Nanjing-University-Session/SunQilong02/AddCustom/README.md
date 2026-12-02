# AddCustom（add_custom）算子开发工程

| 项目 | 内容 |
| --- | --- |
| 算子名称 | add_custom（注册名 AddCustom） |
| 功能 | 逐元素加法 z = x + y |
| Shape | 2 维，[N2, N1] |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
AddCustom/
├── add_custom.json          # 算子原型定义（msopgen 的输入）
├── op_host/
│   ├── add_custom_tiling.h  # TilingData 定义（替换 msopgen 生成的同名文件）
│   └── add_custom.cpp       # Host 侧：Tiling / Shape 推导 / 原型注册（替换生成的同名文件）
├── op_kernel/
│   └── add_custom.cpp       # Kernel 侧：AI Core 核函数实现（替换生成的同名文件）
└── README.md                # 本文件
```

## 环境前提

- 带昇腾 AI 处理器的 Linux 机器（Ascend C 算子工程在 Windows 上无法编译）
- 已安装 CANN（建议 8.0 及以上，本代码按 8.5 接口编写）
- `${INSTALL_DIR}` 为 CANN 安装路径，root 安装默认 `/usr/local/Ascend/cann`
- 芯片型号：在昇腾服务器执行 `npu-smi info` 查看 Name，如 Name=910B 则配置为 `Ascend910B`

## 使用步骤

### 1. 生成算子工程骨架

```bash
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i add_custom.json \
    -c ai_core-Ascend910B \
    -lan cpp \
    -out AddCustom \
    -f aclnn
```

- `-c ai_core-Ascend910B`：按实际芯片型号修改
- `-f aclnn`：生成"简易自定义算子工程"（通过单算子 API aclnn 调用）；去掉该参数则生成完整算子工程

### 2. 替换三个模板文件

用本目录下的文件覆盖生成工程中的同名文件：

| 生成工程中的文件 | 本目录对应文件 |
| --- | --- |
| `AddCustom/op_kernel/add_custom.cpp` | `op_kernel/add_custom.cpp` |
| `AddCustom/op_host/add_custom.cpp` | `op_host/add_custom.cpp` |
| `AddCustom/op_host/add_custom_tiling.h` | `op_host/add_custom_tiling.h` |

### 3. 配置编译参数

编辑 `AddCustom/cmake/config.cmake`：

```cmake
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann CACHE PATH "")  # 改为实际 CANN 安装路径
set(ASCEND_COMPUTE_UNIT ascend910b CACHE STRING "")                 # 改为实际芯片型号
```

### 4. 编译（编译命令）

```bash
cd AddCustom
./build.sh
```

编译成功后，交付件位于 `AddCustom/build_out/op_api/`：

```
op_api/
├── include/aclnn_AddCustom.h   # aclnn 单算子 API 接口头文件
└── lib/libcust_opapi.so        # 单算子 API 动态库（含 kernel 二进制与 tiling）
```

> `./build.sh` 内部会自动完成：kernel 侧 `*.cpp` 经毕昇编译器（ccec_compiler，`-xcce --std=c++17`）编译为 kernel 二进制、Host 侧 tiling 编译为动态库、生成 aclnn 接口并链接为 `libcust_opapi.so`。

## 常见问题

- **kernel 报 `add_custom_tiling.h` 找不到**：将 `op_kernel/add_custom.cpp` 中的包含改为 `#include "../op_host/add_custom_tiling.h"`，或在 `op_kernel/CMakeLists.txt` 的编译选项中增加 `-I../op_host`。
- **芯片 AI Core 数与 `BLOCK_DIM`（默认 8）不匹配**：调整 `op_host/add_custom.cpp` 中 `optiling::BLOCK_DIM`，不得大于芯片 AI Core 总数。
- **原型注册中 `AddConfig("ascend910b")` 与芯片不符**：改为对应芯片型号字符串（如 `ascend910`、`ascend310`）。
- **输入 shape 不满足要求**：本算子要求 x、y 均为 2 维且同 shape，否则 `InferShape` 返回 `GRAPH_FAILED`（不支持广播）。
