# add_custom 自定义算子（Ascend C）

基于 **Ascend C** 编程框架开发的自定义算子，对两个输入张量执行**逐元素加法**。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`、`y`：2 维张量，shape 为 `[N2, N1]` |
| 输出 | `z`：与输入相同的 shape `[N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 执行单元 | 昇腾 AI 处理器 AI Core（Vector 单元，`MTE2 → Vector → MTE3` 流水线） |

## 2. 工程结构

```
add_custom/
├── CMakeLists.txt            # 顶层 CMake 构建配置
├── build.sh                  # 构建入口脚本
├── README.md                 # 本文件
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        #   Host 侧构建配置
│   ├── add_custom.cpp        #   算子原型注册、Shape/数据类型推导、Tiling 实现
│   └── add_custom_tiling.h   #   Tiling 数据定义与注册
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        #   Kernel 侧构建配置
│   └── add_custom.cpp        #   核函数实现（z = x + y）
└── scripts/                  # 辅助脚本及测试/验证脚本
    └── run_test.py           #   算子验证脚本（torch + torch_npu）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| CANN 版本 | CANN 8.0.x 及以上（ascend-toolkit） |
| AI 处理器 | Ascend 910B 系列（build.sh 默认 `--soc=ascend910b`，可按硬件替换，同步修改 `op_host/add_custom.cpp` 中的 `AddConfig`） |
| 操作系统 | Linux（x86_64 / aarch64）；Windows 可在 Git Bash 中构建 |
| 构建工具 | CMake 3.16+、g++（Host 侧）、CANN 自带毕昇编译器（Kernel 侧） |
| 验证环境 | Python 3.7+、torch、torch_npu（与 CANN 版本匹配） |

## 4. 编译命令

1. 激活 CANN 环境（如尚未激活）：

   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ```

2. 在工程根目录（本目录）执行构建：

   ```bash
   bash build.sh                     # 默认参数构建（ascend910b）
   bash build.sh --soc=ascend910b    # 指定 AI 处理器型号
   bash build.sh -j8                 # 指定编译线程数
   bash build.sh --make_clean        # 清理构建产物
   ```

3. 构建产物（`build/` 目录下）：

   - `custom_opp_<os>_<arch>.run`：算子 run 安装包；
   - `op_kernel/ascendc_kernels/binary/<soc>/`：核函数二进制（.o）。

4. 部署算子：

   ```bash
   bash build/custom_opp_<os>_<arch>.run --install-path=<安装目录>
   export ASCEND_CUSTOM_OPP_PATH=<安装目录>
   ```

## 5. 验证方法

验证脚本位于 `scripts/run_test.py`：

1. 确认算子已编译并部署（见第 4 节），且已设置 `ASCEND_CUSTOM_OPP_PATH`；
2. 运行验证脚本：

   ```bash
   python scripts/run_test.py                  # 默认 shape [1024, 1024]
   python scripts/run_test.py --shape 2048 512 # 指定 shape [N2, N1]
   ```

3. 脚本会生成随机 `x`、`y`（float16，ND 格式）并搬运至 NPU，调用 `add_custom`
   算子得到 `z`，再与 CPU 参考结果 `x + y` 逐元素对比（atol/rtol = 1e-2），
   输出最大绝对/相对误差及 `PASS` / `FAIL` 结论。

## 6. 实现要点

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：以 `KernelAdd` 算子类实现逐元素加法，
  数据流为 `Global Memory -(MTE2)-> Local Memory -(Vector Add)-> Local Memory -(MTE3)-> Global Memory`，
  双缓冲（`BUFFER_NUM = 2`）使数据搬运与矢量计算重叠流水。
- **Tiling**（`op_host/add_custom_tiling.h`、`op_host/add_custom.cpp`）：
  Host 侧计算 `totalLength`（总元素数）与 `tileNum`（每核分块数，8），
  `SetBlockDim(8)` 指定 8 个 AI Core 并行；核内按 `blockLength / tileNum / BUFFER_NUM` 切分 tile。
- **算子原型**（`op_host/add_custom.cpp`）：通过 `OpDef` + `OP_ADD` 注册，
  输入输出固定为 `float16` / `ND`，`AddConfig("ascend910b")` 声明支持的 AI 处理器型号（请按实际替换）。
