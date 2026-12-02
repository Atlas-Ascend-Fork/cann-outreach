# Gcd123 自定义算子

基于 AscendC 框架的最大公约数算子。

- 2 输入：`self`、`other`（float16，4 维 ND，shape 满足 broadcast 关系）
- 1 输出：`out`（float16，shape = self 与 other broadcast 后的 shape）

## 文件清单

```
gcd123/
├── build.sh                     # 一键编译脚本（cmake 配置 + 编译 + 生成 .run 包）
├── CMakeLists.txt               # 工程顶层 CMake（声明算子包，添加子目录）
├── gcd123.json                  # 算子原型描述（可选，供 msopgen 使用）
├── scripts/
│   └── local_logic_check.sh     # 本地核心算法正确性检查入口
├── op_host/
│   ├── gcd123.cpp               # TilingFunc、InferShape/InferDataType、OpDef 注册
│   └── CMakeLists.txt           # Host 侧构建（生成 aclnn 调用代码、编译 Tiling 库）
└── op_kernel/
    ├── gcd123.cpp               # Kernel 侧实现（多核切分 + broadcast 索引 + 欧几里得 GCD）
    ├── gcd123_tiling.h          # Host/Kernel 共享 Tiling 结构体
    └── CMakeLists.txt           # Kernel 侧构建（核函数源码配置）
```

## 编译与部署（在装有 CANN Toolkit 的 Linux 环境）

```bash
# 1. 加载 CANN 环境变量（build.sh 内部也会尝试加载）
source /usr/local/Ascend/cann/set_env.sh

# 2. 一键编译（等价于 cmake -S . -B build && cmake --build build --target binary package --parallel 8）
cd gcd123 && bash build.sh

# 3. 部署（.run 安装包输出在 build/ 目录）
./build/custom_opp_*.run
# 或免安装方式：
# export ASCEND_CUSTOM_OPS_PATH=<自定义目录>，把 run 包解压到该目录
```

编译目标由顶层 CMakeLists.txt 中 `ASCEND_SOC_SERIES` 与 `op_host/gcd123.cpp` 中 `AddConfig(...)` 控制，两处需与实际芯片型号一致（如 ascend910b1 / ascend910b / ascend310p）。

## 注意事项

- `op_host/gcd123.cpp` 中 `AddConfig("ascend910b1")` 与 `msopgen -c` 的 SoC 型号需一致并按实际芯片修改。
- float16 输入按整数语义处理：截断为 int32 后用欧几里得算法求 GCD。
- 本工程代码未在昇腾环境实际编译验证，编译通过后建议用 aclnn 接口跑用例验证 broadcast 场景。
