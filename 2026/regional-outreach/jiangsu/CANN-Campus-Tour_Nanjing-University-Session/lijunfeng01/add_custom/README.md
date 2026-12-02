# add_custom 自定义算子（Ascend C）

## 一、算子功能

- **算子名称**：`add_custom`
- **功能描述**：对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。
- **数学公式**：`z = x + y`
- **Shape 形状**：2 维，如 `[N2, N1]`（x、y、z 形状一致）
- **数据类型**：`float16`
- **数据格式**：`ND`

调用示例（PyTorch / torch_npu 环境）：

```python
z = torch.ops.custom.AddCustom(x, y)   # x, y: float16, shape [N2, N1], ND
```

## 二、适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Ubuntu 20.04 / 22.04（x86_64 或 aarch64）或 EulerOS |
| NPU 硬件 | 华为昇腾 910B（Da Vinci 架构） |
| CANN 软件 | CANN 8.0.RC1 及以上版本（含 OpDevKit） |
| Python | 3.7.5 及以上（验证脚本需 torch + torch_npu） |
| PyTorch | 2.x + 对应版本 torch_npu（仅验证时需要） |

## 三、目录结构

```
.
├── op_host/                  # Host 侧实现
│   ├── add_custom.cc         # tiling 计算（TilingAddCustomFunc）、blockDim、Kernel 启动
│   ├── add_custom_tiling.h   # tiling 数据结构（Host / Kernel 共用）
│   └── add_custom.json       # 算子 OpDef 定义
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C 逐元素加法 Kernel
├── scripts/                  # 辅助脚本与验证脚本
│   ├── gen_opdef.py          # 由 add_custom.json 生成算子 proto / tiling 头文件
│   └── verify_add_custom.py  # 算子验证脚本（与 torch.add 结果对比）
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本说明文档
```

## 四、编译命令

```bash
# 1. 加载 CANN 环境（路径以实际安装为准）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 构建（工程根目录执行）
./build.sh
```

构建完成后生成自定义算子包：

```
build/custom_ops/add_custom/
├── libcust_op_add_custom.so  # 自定义算子动态库（Host + Kernel）
├── add_custom.proto          # 算子 proto
├── add_custom_inc.h          # tiling 头文件
└── add_custom.json           # 算子 OpDef 定义
```

> 说明：910B 芯片宏在 `CMakeLists.txt` 中以 `NPU_ARCH_FLAG` 配置（默认 `__DAV_3510__`），
> 其他芯片可按需修改：`cmake -DNPU_ARCH_FLAG=<芯片宏>`。

## 五、验证方法

验证脚本位于 `scripts/verify_add_custom.py`，验证逻辑：

1. 生成随机 2 维 `[N2, N1]` `float16` 张量 `x`、`y`；
2. 调用自定义算子 `torch.ops.custom.AddCustom(x, y)` 得到 `z`；
3. 与 `torch.add(x, y)` 的参考结果对比，最大绝对误差小于阈值（默认 `1e-2`，float16 精度）则验证通过，输出 `[PASS]`。

执行命令：

```bash
# 需已安装 torch + torch_npu，且算子已构建
python scripts/verify_add_custom.py --op-package build/custom_ops/add_custom
```

自定义 shape 与误差阈值：

```bash
python scripts/verify_add_custom.py --op-package build/custom_ops/add_custom \
    --n2 256 --n1 1024 --atol 1e-2
```
