# add_custom 算子工程

## 一、算子功能

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量执行逐元素相加，数学公式为：

```
z = x + y
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `add_custom` |
| 输入 | `x`（float16）、`y`（float16） |
| 输出 | `z`（float16），与输入同 shape |
| Shape | 2 维，如 `[N2, N1]` |
| 数据格式 | ND |
| 数据类型 | float16（half） |

实现要点：

- Host 侧（`op_host/`）完成 shape 推导与 tiling 计算，通过 `AddCustomTilingData` 将元素总数 `size` 与分块次数 `tileNum` 下发给 Kernel；
- Kernel 侧（`op_kernel/`）采用双缓冲（double buffer）流水：`CopyIn -> Compute(AscendC::Add) -> CopyOut`。

## 二、适用环境

- 硬件：昇腾 AI 处理器（默认适配 `Ascend910B1`，可通过环境变量 `SOC_VERSION` 调整，如 `Ascend310B1`）
- 软件栈：CANN Toolkit（建议 7.0 及以上版本），已安装并配置 `ASCEND_HOME_PATH` 环境变量
- 操作系统：Linux（aarch64 或 x86_64 交叉编译环境）
- 依赖：cmake >= 3.16、gcc（支持 C++17）、Python 3（仅验证脚本需要 numpy）

## 三、目录结构

```
add_custom/
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
├── README.md
├── op_host/
│   ├── add_custom.cpp       # Host 侧：shape 推导、tiling、算子注册
│   └── add_custom_tiling.h  # tiling 结构体定义
├── op_kernel/
│   └── add_custom.cpp       # Kernel 侧：Ascend C 核函数实现
└── scripts/
    ├── build_kernel.sh      # Kernel 侧辅助编译脚本（被 CMake 调用）
    ├── gen_data.py          # 测试数据生成脚本
    └── verify_result.py     # 结果验证脚本
```

## 四、编译方法

在 Linux 环境下、进入工程根目录后执行：

```bash
bash build.sh
```

或指定 CANN 路径与芯片型号：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export SOC_VERSION=Ascend910B1
bash build.sh
```

编译产物输出至 `build_out/`：Host 侧动态库 `libcust_op_proto.so` 与 Kernel 侧目标文件 `add_custom.o`。

## 五、验证方法

本工程提供基于 numpy 的数据生成与结果比对脚本：

1. 生成测试数据（float16，shape = [2, 8192]）：

   ```bash
   python3 scripts/gen_data.py
   ```

   在 `scripts/` 目录下生成 `x.bin`、`y.bin`。

2. 在昇腾环境下调用算子（例如通过 aclnn 推理工程或 MindStudio 调试方式加载本算子，执行 `z = x + y`），将输出保存为 `scripts/z.bin`。

3. 比对结果：

   ```bash
   python3 scripts/verify_result.py
   ```

   输出 `PASS: z == x + y` 即表示算子计算正确。

> 注意：测试张量的元素总数应能被 `tileNum * 32 = 256` 整除（本工程 tileNum = 8），否则请相应调整 `op_host/add_custom.cpp` 中的 tileNum。
