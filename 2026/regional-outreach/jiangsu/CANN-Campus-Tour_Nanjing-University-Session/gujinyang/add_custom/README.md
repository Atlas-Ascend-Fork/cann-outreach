# add_custom 算子

基于 Ascend C 实现的逐元素加法自定义算子。

## 算子定义

- **算子名称**：`add_custom`
- **功能**：对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`
- **数学公式**：`z = x + y`
- **Shape**：2 维 `[N2, N1]`
- **数据类型**：`float16`
- **数据格式**：`ND`

## 目录结构

```
add_custom
├── op_host                     // host 侧：tiling 实现
│   ├── add_custom_tiling.cpp   // tiling kernel：计算分块参数
│   └── add_custom_tiling.h     // tiling 数据结构定义
├── op_kernel                   // device 侧：算子核函数
│   └── add_custom.cpp          // Ascend C 核函数：z = x + y
├── scripts
│   └── add_custom.json         // 算子元数据（接口 / dtype / shape / 约束）
├── build.sh                    // 一键构建脚本
├── CMakeLists.txt              // CMake 构建配置
└── README.md
```

## 实现说明

- **Tiling 策略**：将 `[N2, N1]` 展平为一维后按块切分，每块 32768 个 `half`
  （64 KB，适配 L1），块大小对齐到 32 的倍数；末块不足一块时单独处理。
- **核函数流水线**：`TPipe` + `TQue` 标准模型，
  `CopyIn(x) → CopyIn(y) → Add(z = x + y) → CopyOut(z)`，逐块执行。

## 编译

需要装有 CANN 工具链的昇腾 Linux 环境。

```bash
./build.sh                                # 使用默认 ASCEND_HOME_PATH
./build.sh /path/to/ascend-toolkit/latest # 指定工具链路径
```

构建产物输出在 `build_out/` 目录。

## 约束

- `x`、`y`、`z` 同 shape、同 dtype（`float16`）
- 数据格式为 `ND`
