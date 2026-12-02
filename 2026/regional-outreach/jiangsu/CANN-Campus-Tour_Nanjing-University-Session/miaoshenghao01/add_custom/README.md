# add_custom 算子工程

## 一、算子功能

`add_custom` 算子基于 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

- 数学公式：`z = x + y`
- Shape 形状：2 维，如 `[N2, N1]`（Kernel 内部按 `N2*N1` 的一维序列处理）
- 数据类型：`float16`
- 数据格式：`ND`
- 输入：`x`、`y`（均为 `[N2, N1]`）
- 输出：`z`（Shape 与输入一致）

## 二、适用环境

- 硬件：Atlas 推理系列产品 / Atlas 训练系列产品（Ascend 310P、Ascend 910 等支持 Ascend C 的 AI 处理器）
- 软件包：CANN Toolkit 8.0 及以上版本
- 操作系统：Linux（以 openEuler / Ubuntu 为例）
- Python 3.x（仅 scripts/ 下的数据生成与校验脚本需要，需安装 numpy）

## 三、目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # Shape 推导、Tiling 计算与算子注册
│   ├── add_custom_tiling.h   # Tiling 数据结构定义
│   └── CMakeLists.txt
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom.cpp        # Ascend C Kernel（双缓冲、分片流水）
│   └── CMakeLists.txt
├── scripts/                  # 辅助脚本
│   ├── gen_data.py           # 生成输入数据 x.bin、y.bin
│   └── verify_result.py      # 结果校验
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 四、编译命令

1. 配置 CANN 包路径（默认 `/usr/local/Ascend/ascend-toolkit/latest`，可自定义）：

   ```bash
   export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
   ```

2. 执行构建：

   ```bash
   bash build.sh
   ```

   或手动指定路径：

   ```bash
   bash build.sh
   ```

   等效的 CMake 手工构建方式：

   ```bash
   mkdir -p build_out && cd build_out
   cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
   make -j8
   ```

3. 编译产物位于 `build_out/` 目录（包含 Host 侧 tiling 库 `cust_optiling` 与 Kernel 产物）。

## 五、验证方法

1. 生成输入数据（在任意工作目录下执行）：

   ```bash
   python3 scripts/gen_data.py 8 128        # 生成 Shape 为 [8, 128] 的 x.bin、y.bin
   ```

2. 使用 CANN 工具链（如 acl/cann 算子调用框架或自定义的算子调用工程）加载编译产物，调用 `AddCustom` 算子执行计算，得到输出 `z.bin`。

3. 校验结果：

   ```bash
   python3 scripts/verify_result.py 8 128
   ```

   脚本会用 numpy 按 `z = x + y` 计算期望值并与 `z.bin` 逐元素比较，最大误差小于 `1e-3` 时输出 `PASS`，否则输出 `ERROR` 并返回非零退出码。

> 说明：算子的正确性依赖输入总元素数可被（核数 × 分片数）整除；默认 Tiling 配置为单核、8 个分片，如需处理其他规模，请相应调整 `op_host/add_custom.cpp` 中的 `BLOCK_DIM` 与 `TILE_NUM`。
