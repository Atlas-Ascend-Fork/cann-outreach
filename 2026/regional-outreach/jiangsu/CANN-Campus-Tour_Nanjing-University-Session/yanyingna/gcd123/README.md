# gcd123 算子说明

## 一、算子功能

`gcd123` 是基于 AscendC 框架开发的自定义算子，用于计算两个张量逐元素的**最大公约数（GCD，Greatest Common Divisor）**。

- 算子名称：`gcd123`
- 输入：2 个，`self`、`other`
- 输出：1 个，`out`
- Shape：所有输入/输出均为 4 维，形如 `[N4, N3, N2, N1]`
  - `self` 与 `other` 的 Shape 需满足 **Broadcast（广播）** 关系；
  - `out` 的 Shape 与 `self`、`other` 广播后的 Shape 一致。
- 数据类型：`float16`（要求输入为可被 float16 精确表示的整数值，结果为整数）
- 数据格式：`ND`

计算逻辑：对广播后的每个输出元素，按辗转相除法计算 `gcd(self[i], other[i])`。

## 二、适用环境

- 硬件：昇腾 AI 处理器（Atlas 训练/推理系列，Ascend 系列 NPU）
- 软件依赖：
  - CANN Toolkit（AscendC 算子开发框架，建议 7.0 及以上版本）
  - CMake ≥ 3.14、GCC ≥ 7.3
  - Python 3.7+（运行 scripts/ 下的验证脚本，需 numpy）

## 三、目录结构

```
gcd123_project/
├── op_host/                # Host 侧实现（tiling 定义、shape 推导、tiling 函数）
│   ├── gcd123.cpp
│   └── gcd123_tiling.h
├── op_kernel/              # Kernel 侧实现（AscendC 设备侧代码）
│   └── gcd123.cpp
├── scripts/                # 辅助与验证脚本
│   ├── run_verify.sh
│   └── verify_gcd123.py
├── build.sh                # 构建入口
├── CMakeLists.txt          # 构建配置
└── README.md
```

## 四、编译命令

```bash
# 1. 配置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 构建（产物输出到 ./build_out）
bash build.sh

# 或指定输出目录
bash build.sh /path/to/build_out
```

## 五、验证方法

### 1. 参考结果生成与比对（scripts/verify_gcd123.py）

不依赖 NPU 即可生成参考输入/期望输出：

```bash
bash scripts/run_verify.sh
# 生成 gcd123_self.bin / gcd123_other.bin / gcd123_expect.npy
```

算子执行得到输出后，与参考结果比对：

```bash
python3 scripts/verify_gcd123.py \
    --self-shape 4 1 6 1 \
    --other-shape 1 3 6 8 \
    --output-file <算子输出数据文件>
```

脚本内部会先校验两个 shape 是否满足 Broadcast 关系，再按 `math.gcd` 逐元素计算期望值并与算子输出逐元素比对，一致输出 `[PASS]`，否则输出 `[FAIL]` 及最大误差。

### 2. 测试用例示例

| 用例 | self shape | other shape | 输出 shape | 预期 |
| ---- | ---------- | ----------- | ---------- | ---- |
| 同形 | [4,2,6,8]  | [4,2,6,8]   | [4,2,6,8]  | 逐元素 GCD |
| 广播 | [4,1,6,1]  | [1,3,6,8]   | [4,3,6,8]  | 广播后逐元素 GCD |
| 非法 | [4,2,6,8]  | [4,3,6,8]   | -          | shape 推导报错 |

## 六、注意事项

- 输入数据应为 float16 可精确表示的整数（建议 [1, 2048] 范围内的正整数），负数取绝对值后计算，`gcd(x, 0) = |x|`。
- 广播实现基于下标映射逐元素访存，`shape` 中为 1 的维度自动复用。
- 本工程为标准自定义算子工程结构，可接入 CANN 算子打包与部署流程（op_host/op_kernel 由 msopgen/msbuild 工具链识别）。
