# InplaceRsqrt 算子（AscendC）

## 1. 算子功能

`InplaceRsqrt` 是基于 AscendC 框架开发的原位（in-place）逐元素算子：对输入张量 `self` 的每个元素计算 `1/sqrt(x)`，并**直接覆盖写回 `self` 所在的 Global Memory**。

| 项目 | 说明 |
|---|---|
| 算子名称 | InplaceRsqrt |
| 输入 | `self`（float16，4 维，ND） |
| 输出 | `self`（原位覆盖，与输入同名同 Shape） |
| Shape | 4 维 `[N4, N3, N2, N1]`，输出与输入完全一致 |
| 数据类型 | float16 |
| 数据格式 | ND |
| 计算语义 | `out = 1/sqrt(x)`；`rsqrt(0) = inf`，负数产生 `nan`，`nan` 保持 `nan` |
| 计算实现 | Kernel 使用 `AscendC::Rsqrt` 向量接口（底层为 `vrsqrt` 向量指令），按数据块批量向量化，**无逐元素标量循环**；多核按数据块分片并行 |

## 2. 工程结构

```
inplace_rsqrt/
├── build.sh                          # 构建入口
├── CMakeLists.txt                    # 根构建配置（CANN 路径探测、子目录引入）
├── README.md
├── op_host/
│   ├── CMakeLists.txt                # Host 侧编译配置（libinplace_rsqrt_ops.so）
│   ├── inplace_rsqrt_tiling.h        # Host/Kernel 共享的 Tiling 数据结构（纯 POD）
│   └── inplace_rsqrt.cpp             # Shape 推导、Tiling、OpDef 注册
├── op_kernel/
│   ├── CMakeLists.txt                # Kernel 侧编译配置（ccec_compiler → ccexec）
│   └── inplace_rsqrt_kernel.cpp      # AscendC Kernel 实现
└── scripts/
    ├── check_env.sh                  # 环境自检
    └── test_inplace_rsqrt.py         # 验证脚本（CPU 参考模式 / NPU 实测模式）
```

## 3. 适用环境

- 昇腾 AI 处理器（Ascend 310 / 910 系列，AI Core 向量单元）
- CANN 8.0 及以上版本（含 `ccec_compiler`、`ccexec`、`opkg_tool` 等工具链）
- CMake ≥ 3.13.4，GCC 支持 C++17
- 验证脚本：Python 3.7+、NumPy；NPU 实测另需 PyTorch + torch_npu（与 CANN 版本配套）

## 4. 编译命令

```bash
# 1) 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
# 或显式指定：export CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 2) 构建
cd inplace_rsqrt
bash build.sh
```

构建产物（位于 `build/`，不随交付目录提交）：

- `build/op_host/libinplace_rsqrt_ops.so` —— Host 侧算子注册库
- `build/inplace_rsqrt_kernel.bin` —— Kernel 二进制
- `inplace_rsqrt.opkg` —— 算子包（检测到 `opkg_tool` 时自动生成）

> 说明：`ccec_compiler` / `ccexec` / `opkg_tool` 的安装路径随 CANN 版本略有差异，若未在常见路径找到，请调整根 `CMakeLists.txt` 与 `build.sh` 中的搜索路径列表。

## 5. 验证方法

```bash
# 1) 环境自检（CANN、编译工具链、Python 依赖）
bash scripts/check_env.sh

# 2) CPU 参考模式：numpy 实现 1/sqrt(x) 参考值并校验边界语义（无需 NPU）
python3 scripts/test_inplace_rsqrt.py --reference

# 3) NPU 实测模式：需先安装算子包（.opkg）并加载适配器
python3 scripts/test_inplace_rsqrt.py
# 可自定义 Shape：python3 scripts/test_inplace_rsqrt.py --shape 4 3 2 5
```

NPU 模式会构造 float16 随机输入，调用算子后与 numpy 参考值逐元素对比（相对误差阈值 1e-2，float16 精度），并校验 `rsqrt(1)=1`、`rsqrt(4)=0.5`、`rsqrt(0)=inf`、负数→`nan` 等边界语义。

## 6. 注意事项

- 交付目录为纯源码工程，不含 Git 元数据、缓存与编译产物；`build/` 与 `.opkg` 由 `build.sh` 在构建时生成。
- `op_host/inplace_rsqrt_tiling.h` 被 Host 与 Kernel 两侧共享，修改字段时须保持 Host/Device 布局一致（仅限定长 POD）。
- Kernel 按块（默认每块 2048 个元素）批量处理，末尾不满块自动截断；如需调整分块粒度，修改 `inplace_rsqrt_tiling.h` 中的 `INPLACE_RSQRT_DEFAULT_BLOCK_SIZE` 即可。
- 本算子为原位语义：调用后原输入张量内容被覆盖，如需保留原值请在调用前自行拷贝。
