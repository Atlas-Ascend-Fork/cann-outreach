# atanh 算子（Ascend C 自定义算子）

基于 **Ascend C** 框架实现的逐元素反双曲正切算子。

## 1. 算子功能

对输入张量 `x` 的每个元素计算反双曲正切：

```
atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- **输入**：1 个，`x`，`float16`，数据格式 `ND`，形状 4 维 `[N4, N3, N2, N1]`
- **输出**：1 个，`y`，`float16`，数据格式 `ND`，形状与输入相同
- **值域**：`x ∈ (-1, 1)`（`atanh` 在 `x = ±1` 处无定义）
- **计算实现**：kernel 内使用 Ascend C 向量计算原语组合实现
  （`Add` → `Sub` → `Div` → `Log` → `Mul`），不依赖原生 atanh 硬件指令。

### 计算流程

1. **Host 侧 Tiling**：将 4 维 ND 张量展平为一维元素流，按固定块大小
   （`8192` 个元素 = 16KB，16 的倍数满足 `DataCopy` 对齐要求）切分为若干块。
2. **Kernel 侧计算**：各 AICore 以轮询方式领取块；对每个块执行
   `GM→UB 拷贝 → 向量计算 → UB→GM 拷贝`。
   常量 `1.0` 与 `0.5` 预先填充至 UB 常量缓冲区参与运算。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend 310 / 910 系列（支持 Ascend C 向量算子的 AI Core） |
| 软件 | CANN Toolkit（含 Ascend C 算子开发组件 `asc_opc`） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 张量维度 | 4 维 `[N4, N3, N2, N1]` |
| 构建工具 | `cmake >= 3.10`、`make`、GNU GCC |
| 验证依赖 | `python3`、`numpy`、`torch` + `torch_npu`（与 CANN 版本匹配） |

> 说明：`ASCEND_HOME` 指向 `ascend-toolkit` 的 `latest` 软链目录，
> 即执行 `source <ascend-toolkit>/set_env.sh` 后导出的路径。

## 3. 工程结构

```
atanh/
├── op_host/                 # Host 侧实现
│   ├── CMakeLists.txt       #   host 侧构建
│   ├── include/
│   │   └── atanh_tiling.h   #   TilingData 结构 + tiling 声明
│   ├── src/
│   │   └── atanh_tiling.cpp #   tiling 实现（块切分）
│   ├── atanh.def            #   算子定义（opdef）
│   └── atanh.json           #   算子注册信息（opinfo）
├── op_kernel/               # Kernel 侧实现
│   ├── CMakeLists.txt       #   kernel 侧构建（调用 asc_opc）
│   └── atanh_kernel.cpp     #   Ascend C kernel 实现
├── scripts/                 # 辅助 / 验证脚本
│   ├── clean.sh             #   清理构建产物
│   └── test_atanh.py        #   NPU 功能验证脚本
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 顶层构建配置
└── README.md                # 本文件
```

## 4. 编译命令

```bash
# 1. 加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 进入工程根目录并构建
cd atanh
bash build.sh
```

构建产物输出到 `build/` 目录：

- `libatanh_host.so`：host 侧 tiling 库
- `atanh_kernel.so`：`asc_opc` 编译出的 kernel 库
- `atanh.def` / `atanh.json`：算子注册文件

将 `build/` 产物拷贝至 `$ASCEND_HOME/opp/<site>/`（如 `opv8`）即可完成部署；
具体 OPP 目录与版本目录名以所用 CANN 版本为准。

## 5. 验证方法

```bash
# 前提：NPU 设备可用（npu-smi 可见）、torch + torch_npu 已安装、算子已部署
python3 scripts/test_atanh.py
```

脚本逻辑：

1. 生成 4 维 ND `float16` 随机输入（形状 `[1, 4, 32, 64]`，值域 `(-0.99, 0.99)`）；
2. 在 NPU 上执行 atanh 算子；
3. 与 CPU 参考实现 `0.5 * ln((1+x)/(1-x))` 对比，输出最大 / 平均绝对误差；
4. 最大误差 `<= 1e-2`（float16 合理容差）判定为 **PASS**。

> 无 NPU / 未部署时脚本会打印 `[SKIP]` 提示并正常退出，便于先做静态检查。

## 6. 清理

```bash
bash scripts/clean.sh     # 删除 build/ 目录，恢复纯源码状态
```
