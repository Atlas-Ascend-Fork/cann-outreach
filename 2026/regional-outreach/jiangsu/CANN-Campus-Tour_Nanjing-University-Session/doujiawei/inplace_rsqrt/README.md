# InplaceRsqrt 算子（Ascend C）

## 1. 功能

原位计算 `self = 1 / sqrt(self)`，直接覆盖输入张量的内存，不产生额外输出张量。

- 算子名称：`inplace_rsqrt`
- 输入 / 输出：同一个张量 `self`（原位覆盖）
- Shape：4 维 `[N4, N3, N2, N1]`（默认 `[2, 4, 8, 128]`，共 8192 个元素）
- 数据类型：`float16`（Kernel 中为 `half`）
- 数据格式：`ND`
- 核心计算接口：`LocalTensor<T> self`（`T = half`），使用 `AscendC::Rsqrt(self, self, count)` 批量向量化，底层即 `vrsqrt` 向量指令，**无标量循环**
- 实现方式：多核数据并行 + 核内 Tiling 切分 + `BUFFER_NUM=2` 双缓冲流水

> 注意：`rsqrt` 要求输入为正数。样例数据取 `1..16` 的正整数，避开 0 和负数导致的除零 / NaN。

## 2. 适用环境

- 硬件：昇腾 AI 处理器（Ascend 910 / 310P 等支持 Ascend C 的型号）
- 软件：Linux + CANN toolkit（含毕昇编译器、Ascend C API、ACL Runtime）
- 依赖：Python 3（仅 `scripts/` 中的数据生成与校验脚本使用，标准库即可）
- 环境准备：安装固件、驱动和 CANN 后，执行 `source ${ASCEND_HOME_PATH}/set_env.sh`

## 3. 编译命令

在工程根目录执行：

```bash
chmod +x build.sh scripts/run.sh
./build.sh
```

构建产物为 `build/inplace_rsqrt`。也可手动编译：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## 4. 验证方法

在工程根目录执行（需先完成编译）：

```bash
./scripts/run.sh                  # 默认 [2, 4, 8, 128]
./scripts/run.sh 1 2 32 128       # 自定义 Shape
```

流程：`gen_data.py` 生成 `input.bin`（正数）与 `golden.bin`（`1/sqrt(x)`）→ 算子对 `input.bin` 原位计算并写出 `output.bin` → `verify.py` 逐元素比对。

预期输出：

```
[INFO] shape=[2,4,8,128] totalLength=8192 numBlocks=8 tileNum=8 tileLength=64
[PASS] inplace_rsqrt: 8192 elements, max abs error 0.000488281
[PASS] verify: 8192 elements, max abs error 0.000488281
```

也可单独运行算子：

```bash
./build/inplace_rsqrt input.bin output.bin 2 4 8 128
python3 scripts/verify.py
```

> 说明：`run.sh` 产生的 `.bin` 文件为运行数据，不属于交付内容，验证后可直接删除。

## 5. 工程结构

```
inplace_rsqrt/
├── op_host/                      # Host 侧实现与 Tiling
│   ├── inplace_rsqrt.cpp         # ACL 主程序：单块内存原位计算/校验
│   ├── inplace_rsqrt_tiling.h    # TilingData 结构定义
│   └── inplace_rsqrt_tiling.cpp  # Tiling 计算
├── op_kernel/                    # Kernel 侧实现
│   ├── inplace_rsqrt.h           # KernelInplaceRsqrt 类
│   │                             #   核心接口 InplaceRsqrt(LocalTensor<T>& self)
│   │                             #   调用 Rsqrt(self, self, count) 原地覆盖
│   └── inplace_rsqrt.cpp         # 核函数入口
├── scripts/                      # 辅助与验证脚本
│   ├── gen_data.py               # 生成 float16 正数输入与 golden
│   ├── verify.py                 # 结果比对
│   └── run.sh                    # 一键验证
├── build.sh                      # 构建入口
├── CMakeLists.txt                # 构建配置
└── README.md                     # 本文档
```

## 6. 原位实现要点

1. **单块内存**：Host 只申请一块 Device 内存 `dSelf`，输入从它搬入，结果写回它自身；没有独立的输出 GM。
2. **LocalTensor 接口**：核心计算函数签名为 `InplaceRsqrt(LocalTensor<T>& self, uint32_t count)`，`T = half`。
3. **向量指令**：`AscendC::Rsqrt(self, self, count)` 的 dst 与 src 同为 `self`，编译后为 `vrsqrt` 向量指令，一次处理 `count` 个元素，避免标量循环。
4. **流水**：CopyIn 搬入 `self` → Compute 原地 Rsqrt → CopyOut 写回同一 GM 地址，`BUFFER_NUM=2` 使三阶段重叠。

## 7. 关键切分关系

```
blockLength = totalLength / numBlocks
tileLength  = blockLength / tileNum / BUFFER_NUM
loopCount   = tileNum * BUFFER_NUM
约束：numBlocks * loopCount * tileLength == totalLength
```

`float16` 为 2 字节，`DataCopy` 要求 32B 对齐，故 `tileLength` 必须是 16 的倍数；默认参数下 `tileLength=64`，满足对齐。若自定义 Shape 导致无法整除，`ComputeInplaceRsqrtTiling` 会返回错误，需调整 `N4*N3*N2*N1`、`numBlocks` 或 `tileNum`。
