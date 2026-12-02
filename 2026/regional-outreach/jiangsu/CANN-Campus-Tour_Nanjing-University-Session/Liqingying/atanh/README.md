# atanh 算子（AscendC）

## 一、算子功能

`atanh` 算子对输入张量逐元素计算反双曲正切：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 输入：`x`，float16，4 维 Shape `[N4, N3, N2, N1]`，数据格式 ND
- 输出：`y`，float16，与输入同 Shape、同格式
- 输入取值需满足 `|x| < 1`（建议取值范围 `(-0.9, 0.9)`），否则结果无定义

## 二、适用环境

- CANN Toolkit 8.0 及以上版本
- 昇腾 AI 处理器（如 Atlas 800I A2 / Ascend910B 系列）
- Linux 环境（Ubuntu 20.04/22.04 等），Python 3.7+

## 三、工程结构

```
atanh/
├── op_host/            # Host 侧实现（算子注册、Tiling）
│   ├── atanh.cpp
│   └── atanh_tiling.h
├── op_kernel/          # Kernel 侧实现
│   └── atanh.cpp
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     # 生成测试输入数据
│   └── verify_result.py# 结果精度校验
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 四、编译命令

```bash
# 1. 配置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 构建（在工程根目录执行）
bash build.sh

# 也可显式指定目标芯片型号
bash build.sh Ascend910B1
```

构建产物输出在 `build/` 目录下，为可安装的自定义算子包。

## 五、验证方法

```bash
# 1. 生成测试输入数据（默认 Shape [4, 8, 16, 16]，可指定自定义 4 维 Shape）
python3 scripts/gen_data.py
#    或: python3 scripts/gen_data.py 2 3 4 5

# 2. 执行算子（用生成的 input_x.bin 作为输入，得到 output_y.bin）

# 3. 结果校验（与 numpy 参考实现 np.arctanh 对比，容差 1e-2）
python3 scripts/verify_result.py
#    或: python3 scripts/verify_result.py 2 3 4 5
```

`verify_result.py` 输出 `校验通过: max_diff = ...` 表示算子结果与参考实现一致。
