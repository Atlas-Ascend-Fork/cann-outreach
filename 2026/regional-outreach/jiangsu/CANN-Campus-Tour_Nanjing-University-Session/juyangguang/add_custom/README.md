# add_custom 算子

基于 **Ascend C** 实现的逐元素加法算子：`z = x + y`。

## 算子规格

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom`（内部注册名 `AddCustom`） |
| 功能 | 逐元素加法 z = x + y |
| 输入/输出 | x、y：float16 张量；z：float16 张量（与 x 同形状） |
| shape | 2 维，如 `[N2, N1]` |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp        # Ascend C kernel 实现（Device 侧）
├── op_host/
│   ├── add_custom.cpp        # 算子原型注册、shape 推导、tiling（Host 侧）
│   └── add_custom_tiling.h   # host/kernel 共享的 tiling 结构
├── CMakeLists.txt
├── build.sh                  # 一键编译脚本
└── README.md
```

## 编译命令

### 方式一：一键脚本（推荐）

```bash
# 默认 ascend910b，CANN 安装在 /usr/local/Ascend/ascend-toolkit/latest
bash build.sh

# 指定芯片型号与 CANN 路径
bash build.sh ascend910b /usr/local/Ascend/ascend-toolkit/latest
```

产物输出到 `./output/`：
- `add_custom.o` — kernel 二进制（bisheng_compiler 编译）
- `libadd_custom.so` — host 算子信息库

### 方式二：手动编译

```bash
# 1. 编译 kernel（Device 侧）
${CANN_PATH}/compiler/ccec_compiler/bin/bisheng_compiler \
    --kernel-name=add_custom \
    --target=ascend910b \
    -m0 -I${CANN_PATH}/include -I./op_kernel \
    -c op_kernel/add_custom.cpp -o build/add_custom.o

# 2. 编译 host 侧算子信息库
cmake -B build -DCANN_PATH=${CANN_PATH} -DSOC_VERSION=ascend910b
cmake --build build -j
```

### 方式三：使用 CANN 样例工程的 msopst/op frameworks（可选）

若已安装 MindStudio，可将本目录按 CANN 自定义算子工程规范引入，使用
`mindstudio` 或 `msopst` 工具完成编译与单算子测试。

## 环境要求

- CANN Toolkit ≥ 7.0（含 `bisheng_compiler`）
- 首次执行前请设置环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 使用说明（关键点）

- kernel 按块（block）+ 分片（tile）处理：host 侧 tiling 传入拉平后的总长度
  `totalLength = N2 * N1`，kernel 内部按 `totalLength / GetBlockNum()` 分块。
- 双缓冲（`BUFFER_NUM = 2`）用于隐藏 GM 读写与 Vector 计算的延迟。
- 若更换芯片型号（如 `ascend310b`），请同步修改
  `op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")` 一行，并在
  `build.sh` 传入对应 `SOC_VERSION`。
