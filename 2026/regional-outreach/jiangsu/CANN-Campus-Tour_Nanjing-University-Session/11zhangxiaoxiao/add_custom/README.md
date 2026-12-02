# add_custom 算子

基于 Ascend C 实现的逐元素加法自定义算子。

- **功能**：对两个输入张量执行逐元素加法，`z = x + y`
- **shape**：2维，如 `[N2, N1]`
- **数据类型**：float16（half）
- **数据格式**：ND

## 工程结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp      # Kernel实现: KernelAdd类, double buffer流水
├── op_host/
│   ├── add_custom.cpp      # 算子注册: 输入x/y, 输出z, TilingFunc切分
│   └── add_custom_tiling.h # host与kernel共享的Tiling结构体
├── data/
│   ├── gen_data.py         # 生成测试数据 x.bin / y.bin / golden.bin
│   └── verify_result.py    # 结果精度校验
├── CMakeLists.txt          # 使用 add_custom_operator 宏构建算子包
├── build.sh                # 一键编译脚本
└── README.md
```

## 实现说明

- 2维 shape `[N2, N1]` 在 ND 格式下按内存连续存储，kernel 内 flatten 为一维长度 `totalLength = N2 * N1` 处理
- **多核并行**：总数据量按 AI Core 数均分，每个 Core 处理 `blockLength = totalLength / blockDim`
- **核内流水**：Core 内按 `tileNum` 次循环分片，`VecIn → Compute(Add) → VecOut` 三级流水，双缓冲（`BUFFER_NUM = 2`）隐藏搬运时延
- **Tiling**：host 侧根据平台 UB 大小与 AIV 核数自动计算切分参数，通过 `TilingData` 传递给 kernel

## 环境依赖

- Linux + 昇腾 NPU（Atlas A/B 系列）
- CANN Toolkit ≥ 7.0（默认路径 `/usr/local/Ascend/ascend-toolkit/latest`）
- Python 3（numpy，仅测试数据脚本需要）

## 编译

```bash
bash build.sh                                   # 使用默认CANN路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest

# 产物: build/custom_opp_*_linux-*.run 算子包
```

## 安装与运行

```bash
# 1. 安装算子包
chmod +x build/custom_opp_*.run
./build/custom_opp_*.run

# 2. 生成测试数据 (shape=[4,512], float16)
cd data && python3 gen_data.py

# 3. 调用算子推理得到输出 z.bin 后, 校验精度
python3 verify_result.py
# 输出 "test passed!" 表示通过
```

## 自定义测试 shape

修改 `data/gen_data.py` 中的 `N2`、`N1` 即可，Tiling 会自动适配任意 2 维 shape。
