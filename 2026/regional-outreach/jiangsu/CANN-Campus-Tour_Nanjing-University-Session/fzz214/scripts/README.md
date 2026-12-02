# scripts 目录说明

| 脚本 | 用途 | 依赖 |
| ---- | ---- | ---- |
| `verify_cpu.sh` | 编译并运行 CPU 核心逻辑验证（广播 InferShape、Tiling 步长、下标映射、GCD 计算） | g++ |
| `build_npu.sh` | NPU 侧编译封装（内部调用 `build.sh`，可传 SoC 型号参数） | CANN + cmake |
| `gen_project.sh` | 基于 `msopgen` 生成完整算子工程、拷入源码并编译出 `custom_opp_*.run` 安装包 | CANN（含 msopgen） |

## 典型流程

```bash
# 1. 本机快速验证算法逻辑（无需 CANN）
bash scripts/verify_cpu.sh

# 2. NPU 侧编译（装有 CANN 的环境）
bash scripts/build_npu.sh Ascend910B1

# 3. 正式交付：生成完整工程并打包
bash scripts/gen_project.sh ai_core Ascend910B1
```
