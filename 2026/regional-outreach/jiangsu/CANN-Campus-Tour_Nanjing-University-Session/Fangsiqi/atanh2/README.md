# atanh2 算子（AscendC）

## 1. 算子简介

`atanh2` 是一个自定义反双曲正切算子，实现 `y = atanh(x)`。

| 属性 | 说明 |
|------|------|
| 算子名称 | atanh2 |
| 输入/输出 | 1 输入（x），1 输出（y） |
| shape | 4 维，如 [N4, N3, N2, N1]（逐元素算子，仅依赖总元素数） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 框架 | Ascend C |

## 2. 工程结构

```
atanh2/
├── op_host/
│   ├── atanh2.cpp          # 算子注册（GE OpDef）+ Tiling 实现
│   └── atanh2_tiling.h     # TilingData 结构定义（host/kernel 共享）
├── op_kernel/
│   └── atanh2.cpp          # AscendC 核函数（双缓冲流水 + Atanh 向量化指令）
├── scripts/
│   └── verify_result.py    # 精度校验脚本
├── build.sh                # 编译脚本
├── CMakeLists.txt          # CMake 构建配置
└── README.md
```

## 3. 编译

```bash
# 环境要求：已安装 CANN Toolkit 的昇腾 Linux 环境
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/bin/setenv.bash

bash build.sh
# 编译产物在 build/ 目录（atanh2_host.so、atanh2_kernel.so）
```

## 4. 精度校验

```bash
python3 scripts/verify_result.py result.npy golden.npy
# 输出 PASS: N elements verified 表示校验通过
```

## 5. 实现说明

- **核函数**：`KernelAtanh2` 类，`CopyIn → Compute → CopyOut` 三段流水，
  `BUFFER_NUM=2` 双缓冲；计算调用内置向量化接口 `AscendC::Atanh`，无标量循环。
- **Tiling**：host 侧根据输入 shape 计算总元素数 `totalLength`，固定
  `BLOCK_DIM=8`（AI Core 数）、`TILE_NUM=8`（每核 tile 数），通过
  `Atanh2TilingData` 下发给 kernel；kernel 内按 `GetBlockNum()` 均分数据，
  按 `GetBlockIdx()` 定位各自数据段。
- **注册**：host 侧通过 `OP_ADD(Atanh2)` 注册算子，`AICore().SetTiling`
  绑定 TilingFunc，目标芯片 `ascend910b`。
