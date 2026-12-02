# gcd123 算子

基于 AscendC 框架开发的最大公约数(GCD)自定义算子。

## 1. 算子功能

对两个输入张量 `self` 与 `other` 逐元素求最大公约数, 结果写入输出张量 `out`:

```
out[i] = gcd(self[i], other[i])
```

- `self` 与 `other` 的 Shape 需满足 **Broadcast** 关系(对应维相等, 或其中一维为 1);
- `out` 的 Shape 为两输入 **Broadcast 后的 Shape**;
- float16 输入值先按截断取整转为 int32, 取绝对值后用欧几里得辗转相除法求最大公约数,
  结果再转回 float16 输出;
- 边界约定: `gcd(a, 0) = |a|`, `gcd(0, 0) = 0`。

### 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 输入 | `self`: float16, ND; `other`: float16, ND |
| 输出 | `out`: float16, ND |
| Shape | 4 维 `[N4, N3, N2, N1]`(两输入均要求 4 维) |
| Broadcast | 两输入对应维相等或一方为 1; 输出 Shape = Broadcast 后 Shape |
| 执行单元 | AI Core(AICPU) |

### 示例

```
self  = [2, 3, 4, 5]        other = [1, 1, 2, 5]
out   = [1, 1, 2, 5]        (Broadcast 后逐元素求 GCD)
```

## 2. 工程结构

```
gcd123/
├── CMakeLists.txt          # 构建配置(入口)
├── build.sh                # 构建入口脚本
├── README.md               # 本说明文档
├── op_host/                # Host 侧实现
│   ├── CMakeLists.txt
│   ├── gcd123.cpp          # 算子定义(Schema/Shape/类型推断) + Tiling
│   └── gcd123_tiling.h     # Tiling 数据结构(Host/Kernel 共用)
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── gcd123.h            # AscendC 算子内核(GCD 逐元素计算)
└── scripts/                # 辅助/测试脚本
    ├── run_test.sh         # 一键测试(未构建时先自动构建)
    └── test_gcd123.py      # NPU 测试与 CPU 参考实现对比
```

构建产物(编译后生成, 不属于交付文件):

```
output/
├── gcd123.op                   # 算子 Proto
├── libgcd123*.so               # Host 侧库(Tiling 实现)
└── kernels/<SOC_VERSION>/
    └── gcd123_kernel.bin       # 算子 Kernel 二进制
build/                          # CMake 中间产物
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux(Ascend 配套发行版, 如 openEuler / Ubuntu) |
| NPU | Ascend 910 系列(默认 `Ascend910B`), 亦支持 Ascend 310 系列(构建时指定) |
| CANN 工具包 | 8.x(安装后可通过 `set_env.sh` 加载环境) |
| CMake | >= 3.16 |
| Python | 3.x, 安装与 CANN 配套的 `torch` / `torch_npu`(仅测试需要) |

## 4. 编译命令

```bash
# 进入工程根目录
cd gcd123

# 方式一(推荐): 一键构建, 默认目标芯片架构 Ascend910B
bash build.sh

# 方式二: 指定目标芯片架构
bash build.sh Ascend310P3

# 方式三: 手动执行 CMake(需先 source CANN 环境)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit \
         -DSOC_VERSION=Ascend910B
make -j
```

构建成功后, 算子产物统一位于工程根目录下的 `output/`。

## 5. 验证方法

```bash
# 方式一: 一键测试(未构建时自动先构建)
bash scripts/run_test.sh [NPU设备号]

# 方式二: 仅运行测试(需已执行过 bash build.sh)
python3 scripts/test_gcd123.py [NPU设备号]
```

`scripts/test_gcd123.py` 会在 NPU 上调用编译好的 `gcd123` 算子, 并与 CPU 参考实现
(截断取整 + 绝对值 + 辗转相除)逐元素对比, 覆盖以下用例:

| 用例 | self Shape | other Shape | 期望输出 Shape |
| --- | --- | --- | --- |
| 同形状 | `[2,2,2,2]` | `[2,2,2,2]` | `[2,2,2,2]` |
| self 广播 | `[1,1,1,1]` | `[2,2,2,2]` | `[2,2,2,2]` |
| other 广播 | `[2,2,2,2]` | `[1,1,1,1]` | `[2,2,2,2]` |
| 部分维广播 | `[1,3,1,5]` | `[2,3,4,5]` | `[2,3,4,5]` |
| 含 0 与负值 | `[1,1,2,4]` | `[1,1,2,4]` | `[1,1,2,4]` |

全部用例输出 `[PASS]` 且脚本退出码为 0 即验证通过。

## 6. 实现说明与约束

1. **Broadcast 实现**: Host 侧 Tiling 阶段计算两输入在"输出索引空间"上的有效步长
   (广播维步长为 0), Kernel 侧对输出 4 维索引逐元素遍历, 按有效步长定位
   `self` / `other` 中对应元素, 因此可统一处理任意 Broadcast 组合。
2. **数据类型**: 输入输出均为 float16; GCD 在整数域计算(int32),
   因此输入值应在 int32 表示范围内且语义上视为整数。
3. **Shape 约束**: Tiling 阶段要求静态 Shape(不接受动态维), 输出总元素数不超过
   `UINT32_MAX`。
4. **执行单元**: 仅实现 AI Core 路径, 无 CPU 兜底; Kernel 为逐元素标量实现,
   满足功能正确性, 大张量场景可在 Kernel 侧引入 UB 搬数与向量化进一步加速。
5. 不同 CANN 版本的自定义算子搜索路径环境变量名可能略有差异,
   测试脚本使用的为 `ASCEND_CUSTOM_OP_PATH`, 如与实际版本不一致, 请以其官方文档为准。
