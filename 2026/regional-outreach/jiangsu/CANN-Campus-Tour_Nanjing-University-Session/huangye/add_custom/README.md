# add_custom 算子

基于 Ascend C（昇腾 CANN）实现的逐元素加法算子。

## 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 对两个输入张量 x、y 执行逐元素加法，输出 z |
| 数学公式 | `z = x + y` |
| 输入/输出 | x、y：输入张量；z：输出张量 |
| 形状 | 2 维 `[N2, N1]`（ND 格式） |
| 数据类型 | float16（half） |
| 数据格式 | ND |

## 工程结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建脚本
├── op_kernel/
│   ├── add_custom.cpp        # Kernel 侧实现（Ascend C）
│   └── CMakeLists.txt        # 设备侧编译脚本（ccec）
├── op_host/
│   ├── main.cpp              # Host 侧调用与结果校验
│   └── CMakeLists.txt        # Host 侧编译脚本（ACL）
└── README.md
```

## 实现说明

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：`KernelAddCustom` 类采用标准 Ascend C 编程范式——`CopyIn`（GM→Local 搬入）→ `Compute`（`Add` 向量加法指令）→ `CopyOut`（Local→GM 搬出）三级流水，`VECIN/VECOUT` 队列双缓冲（`BUFFER_NUM = 2`），每 tile 处理 1024 个 half 元素。tiling 数据中传入张量总长度 `totalLength`，数据按 AI Core 数量均分。
- **Host 侧**（`op_host/main.cpp`）：初始化 ACL → 生成随机 float16 输入并计算 CPU 期望结果 → 分配 Device 内存并拷入 → 通过 `<<<blockNum, nullptr, stream>>>` 语法启动算子 → 拷回结果与期望值比对（容差 1e-3）→ 释放资源。

## 构建与运行

前置条件：已安装昇腾 CANN 工具包，并设置环境变量：

```bash
source ~/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
```

构建（默认目标芯片 Ascend910B，可用 `-DSOC_VERSION=Ascend310P3` 覆盖）：

```bash
cd add_custom
cmake -B build -DSOC_VERSION=Ascend910B
cmake --build build -j
```

运行：

```bash
./build/op_host/add_custom
```

输出 `[PASSED] add_custom result check passed.` 表示算子计算结果与 CPU 期望一致。

## 备注

- Kernel 侧同样支持 CPU 调试模式（`__CCE_KT_TEST__` 宏），便于在无 NPU 环境下用 icpu 仿真验证逻辑。
- 如需接入 GE 图引擎进行算子原型注册（`op_host` 算子原型/tiling 解析注册），可在此基础上按 CANN 算子开发规范补充 `AddCustom` 原型定义与 shape 推导函数。
