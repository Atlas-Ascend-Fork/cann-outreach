# Gcd123 算子（AscendC）

## 1. 算子功能

`gcd123` 是基于 **AscendC** 框架开发的求**最大公约数（GCD）**的自定义算子，采用
Euclid 辗转相除法逐元素计算。

- **算子名称**：`gcd123`
- **输入**：2 个
  - `self`（float16，ND）
  - `other`（float16，ND）
- **输出**：1 个
  - `out`（float16，ND）
- **Shape 约束**：输入为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足
  **Broadcast** 关系；输出 `out` 的 Shape 与二者 broadcast 后的形状一致。
- **数据类型**：float16（元素语义上为整数值，先转为 int32 计算 GCD，再转回 float16 输出）
- **数据格式**：ND
- **特殊约定**：`gcd(0, x) = x`，`gcd(0, 0) = 0`；负数按绝对值处理。

示例：

```
self  shape = [8, 3, 4, 16]
other shape = [8, 1, 4, 1]
out   shape = [8, 3, 4, 16]   # broadcast 后
```

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas A2 / Ascend 910B 系列（AI Vector Core） |
| CANN | 8.x 及以上（含 `op_def_registry`、`ascendc_library`） |
| 操作系统 | Linux（aarch64/x86_64 均可） |
| 软件 | CMake >= 3.16、GCC（支持 C++17）、Python 3（仅测试脚本需要 numpy） |

部署前请先 source CANN 环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 3. 工程结构

```
gcd123/
├── op_host/                  # Host 侧：算子注册、Shape 推导、Tiling
│   ├── gcd123.cpp            # 算子定义 + InferShape + TilingFunc
│   └── gcd123_tiling.h       # Host/Kernel 共享的 Tiling 数据结构
├── op_kernel/                # Kernel 侧：AI Core 上的计算实现
│   └── gcd123.cpp            # broadcast 逐元素 GCD（Euclid 算法）
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成测试数据与 golden 输出
│   ├── verify_gcd123.py      # 输出校验
│   └── run_test.sh           # 测试流程入口
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 已 source set_env.sh 时：
./build.sh

# 或显式指定 CANN 路径与目标芯片：
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh
KERNEL_TYPE=ascend910b ./build.sh
```

- 默认构建目标为 `ascend910b`，可通过 `KERNEL_TYPE` 环境变量切换。
- 构建产物默认输出到**工程外**的 `/tmp/gcd123_build`（可用 `BUILD_OUT` 覆盖），
  保证交付目录内不产生任何编译产物或缓存。
- Host 侧产物为 `libgcd123_ops.so`；Kernel 侧由 CANN 的 `ascendc_library`
  交叉编译（若 CANN 包未提供该 cmake 模块，则由算子加载/编译框架在部署时处理）。

## 5. 验证方法

1. **生成测试数据**（含 golden 输出，`np.gcd` 整数语义）：

   ```bash
   python3 scripts/gen_data.py --self-shape 8,3,4,16 --other-shape 8,1,4,1 --out-dir scripts/data
   ```

2. **调用算子**：通过推理/训练框架以如下签名调用 `gcd123`，输出写入
   `scripts/data/out.bin`：

   ```
   self  <- scripts/data/self.bin   (float16, ND)
   other <- scripts/data/other.bin  (float16, ND)
   out   -> scripts/data/out.bin    (float16, ND)
   ```

   若提供 `scripts/run_operator.sh`，`run_test.sh` 会自动调用它。

3. **校验输出**：

   ```bash
   python3 scripts/verify_gcd123.py --out scripts/data/out.bin \
                                    --golden scripts/data/golden_out.bin \
                                    --shape 8,3,4,16
   ```

   或使用一键流程（未提供真机调用脚本时自动给出提示）：

   ```bash
   ./scripts/run_test.sh
   ```

校验通过时脚本输出 `[verify] PASS`，退出码为 0。

## 6. 实现说明

- **Tiling**：Host 侧读取两个输入与输出形状，计算 broadcast 后的元素总数，
  按 AI Vector Core 数量将输出元素区间均分到各核，形状信息通过
  `RawTilingData` 下发（结构见 `op_host/gcd123_tiling.h`）。
- **Kernel**：每核对分配到的每个输出元素，将一维下标还原为 4 维下标
  `[n4, n3, n2, n1]`，按 broadcast 规则（形状为 1 的维取下标 0）映射到
  `self`/`other` 的线性偏移并从 GlobalMemory 读取，Euclid 算法求 GCD 后写回。
- **精度**：float16 可精确表示整数（int16 范围内），因此输出应与
  `np.gcd` 的 golden 结果逐元素一致；校验脚本允许 ≤1 的取整误差兜底。

## 7. 约束与注意事项

- 输入必须为 4 维（不足 4 维时框架侧建议先 reshape 补 1）。
- 仅支持 float16 / ND；数据以整数语义参与计算，非整数值行为未定义。
- 两输入各维若均大于 1 且不相等，则不满足 broadcast 关系，Shape 推导报错。
