# add_custom 算子

基于 Ascend C 编程语言开发的自定义算子，实现两个张量的逐元素相加。

## 算子功能

- **算子名称**：add_custom
- **数学公式**：z = x + y
- **输入**：x、y（两个张量）
- **输出**：z（结果张量）
- **Shape**：2 维，如 [N2, N1]
- **数据类型**：float16
- **数据格式**：ND

## 工程目录结构

```
add_custom/
├── op_host/            # Host 侧实现：算子原型注册、InferShape/InferDataType、Tiling 实现
│   ├── add_custom.cpp
│   └── CMakeLists.txt
├── op_kernel/          # Kernel 侧实现：核函数代码与 Tiling 数据结构
│   ├── add_custom.cpp
│   ├── add_custom_tiling.h
│   └── CMakeLists.txt
├── scripts/            # 辅助脚本：数据生成与结果验证
│   ├── gen_data.py
│   └── verify.py
├── build.sh            # 构建入口脚本
├── CMakeLists.txt      # 顶层构建配置
└── README.md           # 本说明文档
```

## 适用环境

- CANN 开发套件（含 ASC CMake modules 与 Ascend C 工具链）
- CMake >= 3.19、GCC/G++ >= 7.5、Python 3、Make
- Ascend AI 处理器（编译前需按实际芯片系列设置 `ASCEND_SOC_SERIES`，并将
  `op_host/add_custom.cpp` 中 `AddConfig("ascendxxx")` 改为对应系列）

## 编译命令

先 source CANN 环境变量，再执行构建脚本：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
./build.sh
```

等价于：

```bash
cmake -S . -B build_out
cmake --build build_out --target binary package --parallel 8
```

编译产物（`.run` 算子安装包）输出在 `build_out/` 目录。

## 验证方法

1. 生成测试数据（二维 float16 的 x、y 及 gold 结果）：

   ```bash
   python3 scripts/gen_data.py
   ```

2. 编译部署算子后，用 aclnn 单算子调用工程读取 `input_x.bin`、`input_y.bin`
   得到 `output_z.bin`。

3. 比对结果：

   ```bash
   python3 scripts/verify.py output_z.bin
   ```

   输出 `[PASS]` 表示 `z = x + y` 结果正确。
