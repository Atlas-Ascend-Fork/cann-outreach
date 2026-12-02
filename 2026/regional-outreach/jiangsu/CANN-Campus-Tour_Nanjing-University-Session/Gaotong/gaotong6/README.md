# add_custom 算子

基于 Ascend C 实现的逐元素加法自定义算子。

## 算子说明

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 功能 | z = x + y（逐元素加法） |
| 输入 | x, y：float16，ND 格式，2 维 [N2, N1] |
| 输出 | z：float16，ND 格式，与输入同形状 |

## 工程结构

```
add_custom/
├── host_code/               # host 侧代码
│   ├── add_custom.cpp       # 算子注册、shape 推导、tiling 实现
│   └── add_custom_tiling.h  # tiling 数据结构定义
├── kernel_code/             # kernel 侧代码
│   └── add_custom_kernel.cpp# Ascend C kernel 实现
├── scripts/                 # 辅助脚本
│   ├── gen_data.py          # 测试数据生成
│   └── verify_result.py     # 结果精度校验
├── build.sh                 # 编译脚本
└── CMakeLists.txt           # CMake 构建配置
```

## 实现要点

- **Kernel 侧**：采用标准 Ascend C 四段式流程（CopyIn → Compute → CopyOut），使用双缓冲（`BUFFER_NUM = 2`）提升流水效率；核心计算调用 `AscendC::Add` 高阶 API；按 tile 分块处理任意长度输入，尾块单独处理。
- **Host 侧**：`InferShape` 从输入推导输出形状；`TilingFunc` 计算总长度、分块数并写入 `TilingData`，通过 tiling 缓冲传递给 kernel。

## 编译命令

```bash
# 1. 先 source CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译（默认 Ascend910B1，可指定其他型号）
bash build.sh Ascend910B1

# 编译产物位于 build_out/ 目录
```

## 运行验证

```bash
# 生成测试数据（64x64 float16）
python3 scripts/gen_data.py

# 运行算子后（需结合 acl 单算子调用方式或 msopst），校验结果
python3 scripts/verify_result.py
```
