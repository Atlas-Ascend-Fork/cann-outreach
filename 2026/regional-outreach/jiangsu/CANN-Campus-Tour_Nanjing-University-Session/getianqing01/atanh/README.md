# gcd123 算子（Ascend C）

## 1. 算子功能

`gcd123` 使用 Ascend C 框架实现，对两个输入张量 `self`、`other` 逐元素求**最大公约数（GCD，Greatest Common Divisor）**，结果写入输出张量 `out`。

- 数学语义：`out[i] = gcd(self[i], other[i])`（元素按 Broadcast 后位置一一对应）
- 输入：`self`、`other`，两者 Shape 满足 **Broadcast（广播）关系**
- 输出：`out`，Shape 等于 `self` 与 `other` 广播后的 Shape
- Shape：4 维，如 `[N4, N3, N2, N1]`（不足 4 维时高位补 1 参与广播）
- 数据类型：`float16`（元素值按可被 fp16 精确表示的整数使用）
- 数据格式：`ND`

### 实现要点

- **Host 侧（`op_host/`）**：完成算子原型注册（`OP_ADD`）、InferShape/InferDataType（4 维广播推导）与 Tiling 实现（校验广播合法性、计算各维步长、划分 AI Core）。
- **Kernel 侧（`op_kernel/`）**：核函数 `gcd123` 按输出一维下标分解 4 维坐标，经各输入自身步长完成广播定位后，用欧几里得算法逐元素求 GCD（先取绝对值，`gcd(a, 0) = a`）。当前为正确性优先的标量参考实现，可在此基础上做向量化优化。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（默认 `ascend910b`，Atlas A2 系列；其他形态请同步修改 `op_host/gcd123.cpp` 中 `AddConfig` 与 CMake 的 `ASCEND_SOC_SERIES`） |
| CANN 软件包 | 8.x 及以上（提供 `npu_op_*` ASC CMake modules 与 AscendC 编译工具链） |
| 操作系统 | Linux（aarch64/x86_64，已配置昇腾驱动与固件） |
| 环境变量 | 已 source CANN 的 `setenv.bash` |
| 编译依赖 | CMake ≥ 3.19、GCC、bash |

## 3. 工程结构

```
gcd123/
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 顶层构建配置（算子包声明）
├── README.md
├── op_host/
│   ├── gcd123.cpp              # Host 侧：原型注册、InferShape/InferDataType、Tiling
│   └── CMakeLists.txt          # Host 侧构建配置（aclnn 代码生成 + Tiling 库）
├── op_kernel/
│   ├── gcd123.cpp              # Kernel 侧：核函数实现
│   ├── gcd123_tiling.h         # Host/Kernel 共享的 TilingData 结构体
│   └── CMakeLists.txt          # Kernel 侧构建配置
└── scripts/
    ├── check_project.sh        # 工程结构/交付内容自检脚本（只读）
    └── verify_gcd123.py        # 算子功能验证脚本（需昇腾环境）
```

## 4. 编译命令

```bash
cd gcd123
./build.sh                 # 默认目标 ascend910b
./build.sh ascend910b1     # 或显式指定产品形态
```

等价的手动命令：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel $(nproc)
```

编译成功后，`build/` 下生成 `.run` 格式算子安装包。将其安装到 CANN 目录：

```bash
./build/custom_opp_*.run
# 部署后算子位于 $ASCEND_OPP_PATH/vendors/customize/ 下
```

## 5. 验证方法

1. **结构自检**（任意环境，只读）：

   ```bash
   bash scripts/check_project.sh
   ```

2. **功能验证**（需昇腾环境，先完成第 4 步的编译与部署）：

   ```bash
   python3 scripts/verify_gcd123.py
   ```

   脚本以 `[2,3,1,4] × [1,3,2,4]` 的广播场景调用算子，并与 numpy 参考实现逐元素比对，全部一致输出 `PASS`。

3. **手写用例**：也可基于部署生成的 `aclnn_gcd123.h` 单算子 API 自行构造输入调用，核对 `out = gcd(self, other)`，注意元素应使用 fp16 可精确表示的非负整数（如 0~2048 范围）。
