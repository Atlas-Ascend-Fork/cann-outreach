# ReLU 自定义算子（AscendC / float16 / ND）

## 工程结构
```
relu_custom/
├── op_kernel/relu_custom.cpp      # device 侧 kernel：y = max(x, 0)
├── op_host/relu_custom.cpp        # host 侧：shape/dtype 推导 + tiling + 算子注册
├── op_host/relu_custom_tiling.h   # tiling 数据结构
├── CMakeLists.txt
└── build.sh
```

## 说明
- 输入：`x`，float16，4D `[N4, N3, N2, N1]`，Format = ND（按一维元素流处理）
- 输出：`y`，float16，shape 与输入一致
- 计算逻辑：`y = max(x, 0)`，双缓冲流水 + 多核并行 + 尾块处理

## 编译命令（Linux + CANN 环境）
```bash
# 1. NPU 编译（默认，Atlas A2 / Ascend 910 系列）
cd relu_custom
bash build.sh

# 2. CPU 调试模式编译（无需 NPU 卡，可本地调试算子逻辑）
bash build.sh cpu

# 产物：build/librelu_custom.so
```

## 环境要求
- CANN Toolkit >= 7.0（含 AscendC 编译工具链）
- 默认 CANN 路径：`/usr/local/Ascend/ascend-toolkit/latest`，
  可通过 `export ASCEND_CANN_PACKAGE_PATH=<你的路径>` 覆盖
- 运行前执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`

## 验证提示
- CPU 模式编译产物可直接在 x86/ARM 主机上调试 kernel 逻辑；
- NPU 模式产物可配合 ACL / aclnn 框架调用，或使用 `msopst` 做算子 ST 测试。
