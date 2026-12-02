# atanh 算子（AscendC 框架）

## 1. 算子功能

`atanh` 是反双曲正切函数算子，基于 AscendC（昇腾 CANN）框架开发。

- 输入：`x`，4 维张量 `[N4, N3, N2, N1]`，数据类型 `float16`，数据格式 `ND`
- 输出：`y`，与输入同 shape、同类型、同格式
- 计算公式：`y = atanh(x) = 0.5 * (ln(1 + x) - ln(1 - x))`

实现说明：
- Host 侧完成 shape 推导（输出与输入一致）、数据类型推导与 tiling 切分（单核分片循环，分片长度按 8 元素对齐，最大 4096 元素）。
- Kernel 侧先将 `float16` 输入 Cast 为 `float32` 计算，再 Cast 回 `float16` 输出，提高数值精度；采用双缓冲（`BUFFER_NUM = 2`）流水搬运。

注意：`|x|` 接近 1 时 `ln(1±x)` 数值不稳定，测试数据应避开该区域（见验证方法）。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（ascend910 / ascend910b / ascend310p） |
| 软件 | CANN Toolkit（含 AscendC 开发框架），Linux 环境 |
| 编译器 | GCC（C++17） |

## 3. 工程目录

```
atanh_custom/
├── op_host/                  # Host 侧实现
│   ├── atanh.cpp             # 算子定义、shape/数据类型推导
│   ├── atanh_tiling.cpp      # tiling 实现
│   └── atanh_tiling.h        # tiling 数据结构定义
├── op_kernel/
│   └── atanh.cpp             # Kernel 侧实现
├── scripts/
│   ├── gen_data.py           # 测试数据生成脚本
│   └── verify_result.py      # 结果比对脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本说明文件
```

## 4. 编译命令

```bash
cd atanh_custom
chmod +x build.sh
./build.sh                                   # 使用默认 CANN 路径
# 或指定 CANN 安装路径：
./build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建产物输出至 `build_out/` 目录。

## 5. 验证方法

（1）在开发环境生成测试数据（shape 为 4 维，如 [4, 8, 16, 16]）：

```bash
python3 scripts/gen_data.py input_x.bin golden_y.bin 4,8,16,16
```

（2）将 `input_x.bin` 通过 CANN 的 acl/aclnn 单算子调用流程或平台化单算子测试框架送入算子执行，得到输出 `output_y.bin`。

（3）比对实际输出与标准输出：

```bash
python3 scripts/verify_result.py output_y.bin golden_y.bin
```

输出 `Test Pass` 表示验证通过（默认相对误差阈值 1e-2，可通过第三个参数调整）。

说明：本工程未包含单算子执行用例框架，`scripts/` 下脚本负责数据构造与结果比对；执行环节依赖实际的昇腾运行环境。
