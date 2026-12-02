# AddCustom 算子（Ascend C）

## 1. 算子功能

`AddCustom`（实现名 `add_custom`）基于 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- 输入：`x`、`y`，2 维张量，Shape 形如 `[N2, N1]`
- 输出：`z`，与输入同 Shape
- 数据类型：`float16`（half）
- 数据格式：`ND`

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas A2 系列训练/推理产品（Ascend 910B，默认 `ascend910b`） |
| CANN Toolkit | 8.0 及以上版本（依赖 `npu_op_*` 系列 CMake modules） |
| 操作系统 | Linux（x86_64 / aarch64） |
| 构建工具 | CMake >= 3.19、GCC、Python 3（仅验证脚本需要） |
| 验证依赖（可选） | torch、torch_npu |

如部署在其他型号（如 `ascend310b` 等），需同步修改：

- `op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")`；
- 构建时通过 `bash build.sh -v <soc_version>` 传入对应型号。

## 3. 工程结构

```
add_custom/
├── op_host/                      # Host 侧实现
│   ├── add_custom_tiling.h       # Tiling 数据结构定义与注册
│   ├── add_custom.cpp            # 算子原型注册、Shape/DataType 推导、Tiling 实现
│   └── CMakeLists.txt
├── op_kernel/                    # Kernel 侧实现
│   ├── add_custom.cpp            # Ascend C 核函数实现
│   └── CMakeLists.txt
├── scripts/                      # 辅助及验证脚本
│   ├── build_and_install.sh      # 一键编译并部署算子包
│   └── verify_add_custom.py      # Python 结果验证脚本
├── build.sh                      # 构建入口
├── CMakeLists.txt                # 构建配置
└── README.md
```

## 4. 编译命令

在 Linux 环境的工程根目录执行：

```bash
bash build.sh
```

或指定 SoC 型号：

```bash
bash build.sh -v ascend910b
```

也可自定义 CANN 安装路径：

```bash
CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest bash build.sh
```

编译成功后，产物（`.run` 算子安装包等）输出在 `build/` 目录下。

## 5. 部署

```bash
bash scripts/build_and_install.sh
```

该脚本会完成编译并将 `.run` 包安装到 CANN 目录，算子库部署在
`$ASCEND_OPP_PATH/vendors/customize/` 下；脚本同时会导出
`op_api/lib` 到 `LD_LIBRARY_PATH`。

## 6. 验证方法

部署完成后，在安装有 torch 与 torch_npu 的环境执行验证脚本：

```bash
python3 scripts/verify_add_custom.py
```

脚本会在 NPU 上构造多组二维 `float16` 张量，调用部署后的
`AddCustom` 算子计算 `z = x + y`，并与 torch_npu 内置加法结果
逐元素比对（容差 `rtol=1e-4, atol=1e-4`），全部用例通过时输出
`All cases passed.` 并返回 0。

> 说明：本工程按要求仅生成工程文件，未在当前机器执行编译、运行或测试。
