# atanh 算子（AscendC 自定义算子工程）

## 一、算子功能

`atanh` 算子实现逐元素的反双曲正切运算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- **输入**：1 个，`x`，float16
- **输出**：1 个，`y`，float16
- **Shape**：4 维，如 `[N4, N3, N2, N1]`，输入输出 shape 一致
- **数据格式**：ND
- **数据类型**：float16（half）
- **实现方式**：Host 侧完成 shape 推导与 Tiling 切分（按 AIV 核数均分数据，每核再按 tile 双 buffer 流水处理）；Kernel 侧调用 AscendC 高阶数学 API `Atanh` 完成逐元素计算

## 二、适用环境

- 硬件：Atlas A2 / Atlas 800I A2 等支持 AscendC 算子开发的昇腾 AI 处理器
- 软件：CANN Toolkit 8.0 及以上版本，配套固件/驱动
- 编译依赖：CMake ≥ 3.16、GCC（支持 C++17）、Python 3（测试脚本需要 numpy、torch、torch_npu）

## 三、工程目录

```
atanh/
├── op_host/            # Host 侧实现
│   ├── atanh.cpp       #   shape 推导、dtype 推导、Tiling 实现、算子注册
│   └── atanh_tiling.h  #   Tiling 数据结构定义
├── op_kernel/          # Kernel 侧实现
│   └── atanh.cpp       #   Kernel 入口与流水化计算
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     #   测试数据生成脚本
│   └── test_atanh.py   #   端到端验证脚本
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md           # 本说明文档
```

## 四、编译方法

在昇腾环境（已安装 CANN Toolkit）下，在工程根目录执行：

```bash
bash build.sh
```

如 CANN 安装在非默认路径，可显式传入：

```bash
bash build.sh /path/to/ascend-toolkit/latest
```

编译产物输出到 `dist/` 目录，其中 `dist/libatanh.so` 为 Host 侧算子库，供验证脚本加载。

## 五、验证方法

1. **生成测试数据**（输入与 numpy golden，已包含在下一步自动执行）：

   ```bash
   python3 scripts/gen_data.py 4 4 4 4     # 可自定义 4 维 shape
   ```

2. **执行端到端验证**（需昇腾环境、torch 与 torch_npu）：

   ```bash
   bash build.sh
   python3 scripts/test_atanh.py
   ```

   脚本会自动加载数据 → 在 NPU 上执行 `atanh` 算子 → 与 `0.5 * ln((1+x)/(1-x))` 的 numpy golden 结果对比，float16 容差为 1e-2，通过时输出“验证通过”。

## 六、注意事项

- 输入数据取值需在 `(-1, 1)` 区间内，否则 atanh 结果无意义（测试脚本已将输入限制在 `(-0.99, 0.99)`）。
- Tiling 中单 tile 最大元素数为 16384，超大规模张量会自动分 tile 循环处理，无输入规模限制。
