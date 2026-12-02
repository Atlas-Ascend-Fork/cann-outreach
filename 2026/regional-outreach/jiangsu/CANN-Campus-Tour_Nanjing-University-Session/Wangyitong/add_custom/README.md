# add_custom Ascend C 算子

`add_custom` 对两个二维 `float16`、`ND` 输入张量执行逐元素加法：

```text
z = x + y
x, y, z: [N2, N1], dtype=float16, format=ND
```

输入 `x`、`y` 必须具有完全相同的二维 shape，输出 `z` 与输入 shape、dtype 相同。实现支持非 32 字节对齐的尾块，shape 总元素数可以为任意非负整数；零元素张量不会写入 GM。

## 文件说明

```text
add_custom/
├── add_custom.json                 # msopgen 算子原型
├── op_host/
│   ├── add_custom.cpp              # tiling、shape/dtype 推导、算子注册
│   └── add_custom_tiling.h         # host/device 共用 tiling 数据结构
├── op_kernel/
│   └── add_custom.cpp              # Ascend C kernel
├── scripts/
│   └── build.sh                    # 生成 CANN 工程并编译
└── README.md
```

## Kernel 实现要点

- 按 AI Core 数量切分总元素数，每个 core 的起始地址按 16 个 `half`（32 字节）对齐。
- 每个 core 再按最多 8192 个 `half` 分块，使用 double buffer。
- 输入和输出使用 `DataCopyPad`，可正确处理最后一块不足 32 字节的情况。
- 使用 `AscendC::Add` 完成 `z = x + y`。

## 编译环境

需要 Huawei CANN Toolkit 开发环境、`msopgen`、CMake 和对应 SoC 的 Bisheng 编译器。下面命令应在已安装 CANN 的 Linux 环境或 WSL 中执行。

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/set_env.sh"
cd /path/to/add_custom
bash scripts/build.sh --soc ascend910b --cann "${ASCEND_HOME_PATH}" --jobs 8
```

若 CANN 安装在非默认路径，可直接指定。其他 SoC 也通过 `--soc` 指定，例如：

```bash
bash scripts/build.sh --soc ascend310p
```

脚本会先调用 `msopgen` 生成与当前 CANN 版本匹配的工程，再安装本目录中的 host/kernel 源码，最后执行 CMake 配置和编译。生成工程位于 `build/generated`。

注意：不同 CANN 版本可能对 `ascend910b`、`ascend310p` 等 SoC 标识和自定义算子打包方式有差异；请使用目标环境实际支持的 `--soc` 值。
