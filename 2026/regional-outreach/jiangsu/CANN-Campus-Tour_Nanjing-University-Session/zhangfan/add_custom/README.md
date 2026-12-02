# add_custom 算子（Ascend C）

对两个输入张量 x、y 执行逐元素加法，返回结果张量 z。

- 数学公式：`z = x + y`
- 数据类型：float16（half）
- 数据格式：ND，shape 为 2 维 `[N2, N1]`
- 目标硬件：Ascend NPU（Ascend C 编程语言）

## 工程结构

```
add_custom/
├── op_host/                  # host 侧
│   ├── add_custom_tiling.h   # tiling 数据结构定义
│   ├── add_custom_tiling.cpp # tiling 计算与核数分配
│   └── add_custom.cpp        # 算子原型注册（AddCustom）
├── op_kernel/                # device 侧
│   └── add_custom.cpp        # 核函数：CopyIn/Compute/CopyOut 三段流水
├── test/
│   └── main.cpp              # 单算子直调测试与精度校验
├── scripts/                  # 部署脚本（可放 custom_opp 打包脚本）
├── build.sh                  # 一键编译
└── CMakeLists.txt
```

## 编译与运行

```bash
bash build.sh                                    # 默认 CANN 路径
bash build.sh /path/to/ascend-toolkit            # 自定义 CANN 路径

# 运行（在有 NPU 卡的环境）
adb push build/add_custom_npu /data/local/tmp/
adb shell "cd /data/local/tmp && chmod +x add_custom_npu && ./add_custom_npu"
# 预期输出：test pass, mismatch = 0/32768
```

## 设计说明

- **并行策略**：`op_host` 侧 TilingFunc 将 totalLength 均分到 `MAX_BLOCK_DIM` 个
  AI Core，每核再分 `TILE_NUM=8` 片，流水执行。
- **核函数**：双缓冲（BUFFER_NUM=2）让 DMA 搬运与向量加法重叠；核心计算为
  向量指令 `Add(zLocal, xLocal, yLocal, tileLength)`。
- **tiling 传递**：host 写入 `[totalLength, tileNum, blockDim]` 三个 uint32，
  device 侧以 `AddCustomTilingData` 结构体解析，两侧文件须保持一致。
- 2 维 `[N2, N1]` ND 张量按连续一维数据流处理，与具体维度解耦，改 shape
  只需调整 test/main.cpp 中的常量。
