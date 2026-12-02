# add_custom 算子（Ascend C）

## 1. 功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- 算子名称：`add_custom`
- 输入：`x`、`y`；输出：`z`
- Shape：2 维 `[N2, N1]`（默认 `[64, 128]`，共 8192 个元素）
- 数据类型：`float16`（Kernel 中为 `half`）
- 数据格式：`ND`
- 实现方式：多核数据并行 + 核内 Tiling 切分 + `BUFFER_NUM=2` 双缓冲流水（CopyIn → Compute → CopyOut）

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

构建产物为 `build/add_custom`。也可手动编译：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## 4. 验证方法

在工程根目录执行（需先完成编译）：

```bash
./scripts/run.sh          # 默认 [64, 128]
./scripts/run.sh 32 256   # 自定义 shape
```

流程：`gen_data.py` 生成 `input_x.bin`、`input_y.bin`、`golden_z.bin` → 运行算子写出 `output_z.bin` → `verify.py` 逐元素比对。

预期输出：

```
[INFO] shape=[64,128] totalLength=8192 numBlocks=8 tileNum=8 tileLength=64
[PASS] add_custom: 8192 elements, max abs error 0.000000
[PASS] verify: 8192 elements, max abs error 0.000000
```

也可单独运行算子：

```bash
./build/add_custom input_x.bin input_y.bin output_z.bin 64 128
python3 scripts/verify.py
```

> 说明：`run.sh` 产生的 `.bin` 文件为运行数据，不属于交付内容，验证后可直接删除。

## 5. 工程结构

```
add_custom/
├── op_host/                  # Host 侧实现与 Tiling
│   ├── add_custom.cpp        # ACL 主程序：内存申请/搬运/Kernel 启动/校验
│   ├── add_custom_tiling.h   # TilingData 结构定义
│   └── add_custom_tiling.cpp # Tiling 计算
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom.h          # KernelAdd 类（CopyIn/Compute/CopyOut）
│   └── add_custom.cpp        # 核函数入口
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成 float16 输入与 golden
│   ├── verify.py             # 结果比对
│   └── run.sh                # 一键验证
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文档
```

## 6. 关键切分关系

```
blockLength = totalLength / numBlocks
tileLength  = blockLength / tileNum / BUFFER_NUM
loopCount   = tileNum * BUFFER_NUM
约束：numBlocks * loopCount * tileLength == totalLength
```

`float16` 为 2 字节，`DataCopy` 要求 32B 对齐，故 `tileLength` 必须是 16 的倍数；默认参数下 `tileLength=64`，满足对齐。若自定义 shape 导致无法整除，`ComputeAddCustomTiling` 会返回错误，需调整 `N2*N1`、`numBlocks` 或 `tileNum`。
