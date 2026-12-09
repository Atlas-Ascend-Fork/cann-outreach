# gcd123 —— AscendC 求最大公约数算子

基于 CANN 自定义算子工程（msopgen 结构）实现的逐元素 GCD 算子，支持任意广播（Broadcast）。

## 1. 算子规格

| 项目 | 内容 |
|------|------|
| 算子名称 | `gcd123` |
| 功能 | 求最大公约数：`out[i] = gcd(\|self[i]\|, \|other[i]\|)` |
| 输入 | `self`（float16, ND）、`other`（float16, ND） |
| 输出 | `out`（float16, ND） |
| Shape | 4 维 `[N4, N3, N2, N1]`（动态）；输入可为更低维（如 1D），按右侧对齐广播补全 |
| Broadcast | self / other 满足 numpy 风格广播；out Shape = 广播结果 Shape |
| 数据类型 / 格式 | float16 / ND |
| 框架 | AscendC（AI Core） |

### 数学语义（float16 的 GCD 定义）

1. 取绝对值；
2. **向零截断取整**（输入的小数部分丢弃）；
3. 欧几里得算法求最大公约数，结果非负；
4. 写回 float16。

边界行为：`gcd(0, 0) = 0`，`gcd(0, x) = |x|`，负数按绝对值处理。
安全性：float16 最大有限值为 65504，截断到 int32 必然无损、无溢出。
（输入含 NaN/Inf 时行为未定义，请使用有限值。）

## 2. 目录结构

```
gcd123/
├── gcd123.json                 # msopgen 算子原型定义（生成工程骨架用）
├── build.sh                    # 编译入口（本目录直接编译用）
├── CMakeLists.txt              # 顶层 CMake
├── CMakePresets.json           # 编译预设（型号 / CANN 路径在此配置）
├── op_host/
│   ├── gcd123.cpp              # ★ 原型注册 + InferShape（广播推导）+ TilingFunc
│   ├── gcd123_tiling.h         # TilingData 定义（与 op_kernel 同内容，保留一份）
│   └── CMakeLists.txt
├── op_kernel/
│   ├── gcd123.cpp              # ★ 核函数：广播索引映射 + 欧几里得 GCD
│   ├── gcd123_tiling.h         # TilingData 定义
│   └── CMakeLists.txt
└── test/
    ├── ref_gcd.py              # CPU 参考实现（numpy）
    ├── test_gcd123.py          # torch 单算子测试（含广播 / 边界用例）
    └── gcd123_st_case.json     # msOpST 测试用例定义
```

### 核函数设计要点（op_kernel/gcd123.cpp）

- **广播索引映射**：每个输出元素线性下标 `gi` 分解为 4 维坐标 `(c0..c3)`，
  输入下标 = `Σ (c_k % shape_k) * stride_k`。`shape_k == 1`（广播维）时坐标恒为 0，
  天然覆盖“相同 Shape / 中间维广播 / 标量广播 / 低维输入”等全部组合。
- **多核切分**：Host 侧 `SetBlockDim(8)`；核侧每核处理输出连续区间
  `[perCore*idx, perCore*idx+perCore)`，总元素不足时多余核自动空转。
- **计算**：逐元素 标量 GCD（功能实现，覆盖任意广播）。
  性能优化方向：self/other 与输出同 Shape（无广播）时可加 LocalTensor 分块 +
  向量指令快路径。

## 3. 编译部署（在安装了 CANN 的 Linux + NPU 机器上）

> 需要修改：`CMakePresets.json` 中 `ASCEND_COMPUTE_UNIT`（AI 处理器型号，
> 如 `ascend910b` / `ascend910_93` / `ascend310p`）与
> `ASCEND_CANN_PACKAGE_PATH`（CANN 安装目录）；`op_host/gcd123.cpp` 中
> `AICore().AddConfig("ascend910b")` 同步改为实际型号。

### 方式一：本目录直接编译（推荐）

```bash
cd gcd123
./build.sh
# 产物: build_out/custom_opp_ubuntu_x86_64.run
./build_out/custom_opp_ubuntu_x86_64.run        # 安装
source ~/vendors/customize/bin/set_env.bash     # 使算子生效（安装路径以实际为准）
```

### 方式二：msopgen 生成骨架后替换文件（版本兼容性最好）

若本目录 CMake 与你的 CANN 版本不完全匹配，用骨架的构建脚本：

```bash
msopgen gen -i gcd123.json -c ai_core-ascend910b -lan cpp -out Gcd123_skeleton
```

然后把本目录实现文件复制覆盖到骨架（★ 文件）：

| 本目录 | 骨架目标位置 |
|--------|--------------|
| `op_host/gcd123.cpp` | `op_host/gcd123.cpp` |
| `op_host/gcd123_tiling.h` | 骨架中 tiling 头文件位置（`op_host/` 或 `op_kernel/`，取决于 CANN 版本；**只保留一份**） |
| `op_kernel/gcd123.cpp` | `op_kernel/gcd123.cpp` |

之后按骨架 README 修改 `CMakePresets.json` 并执行骨架的 `./build.sh`，后续安装/部署同方式一。

## 4. 测试

```bash
# 单算子 torch 测试（需先完成安装 + set_env.bash）
python3 test/test_gcd123.py

# msOpST 流程（可选，替代 torch 测试）
export DDK_PATH=<CANN安装目录>
cd <CANN安装目录>/python/site-packages/bin
./msopst run -i <path>/gcd123/test/gcd123_st_case.json -soc <soc_version> -out <out_dir>
```

torch 测试调用 `torch_npu.npu_gcd123(self, other)`（由算子包安装时自动注册的
Python 绑定提供）；若绑定名不同，请在 `test_gcd123.py` 中确认实际注册的函数名。

## 5. 常见问题

| 现象 | 处理 |
|------|------|
| 编译报找不到 `ASCEND` CMake 包 | 检查 `CMakePresets.json` 的 `ASCEND_CANN_PACKAGE_PATH` 是否指向 `ascend-toolkit/latest` |
| 运行时提示算子不存在 | 确认已执行 `source .../set_env.bash`，且 `ASCEND_COMPUTE_UNIT` 与实际 NPU 型号一致 |
| msopgen 要求算子名大写开头 | 将 `gcd123` 全部改为 `Gcd123`（json、核函数名、`REGISTER_TILING_DATA_CLASS`、测试 "op" 字段保持一致）即可，代码无需其他改动 |
| include 路径报错（tiling 头文件） | 以骨架生成的 include 目录为准；两份 `gcd123_tiling.h` 内容相同，保留骨架期望位置的那份 |

## 6. 验证状态说明

- 本仓库交付于 Windows 环境，**未执行 NPU 编译/运行**（CANN 工具链仅 Linux 可用）。
- 已在本机对“广播索引映射 + GCD 数学逻辑”用独立脚本逐元素复算验证（随机 Shape/随机值 100% 一致）。
- 请在 CANN 环境执行第 3、4 节流程完成最终验证。
