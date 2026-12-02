# add_custom 自定义算子 (Ascend C)

对两个 2D float16 ND 格式张量 `x, y` 执行逐元素加法：`z = x + y`。

## 工程结构

```
add_custom/
├── CMakeLists.txt              # 顶层 (编译 host so)
├── build.sh                    # 一键编译打包脚本
├── op_proto/
│   └── add_custom.proto        # 算子定义 (x/y/z: float16, ND)
├── op_host/
│   ├── CMakeLists.txt
│   └── add_custom.cpp          # 形状/类型推断 + tiling 计算 + 算子注册
└── op_kernel/
    ├── CMakeLists.txt          # kernel 手工编译备选
    ├── add_custom.cpp          # Ascend C kernel (多核并行逐元素加)
    └── add_custom_tiling.h     # host/kernel 共享 tiling 结构
```

## 编译 (Linux + CANN 8.x + NPU)

```bash
cd add_custom
bash build.sh
# 产物: output/AddCustom.tgz 算子包
```

或分步执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build && cmake --build build -j8
${ASCEND_HOME}/tools/ops/ops-build/bin/op-build \
    --pkg_path ./output --op_type AddCustom --pkg_so ./build/op_host/AddCustom.so
```

## 使用

```bash
cd output && tar -zxvf AddCustom.tgz
export ASCEND_CUSTOM_OPS_PATH=$PWD   # 按 CANN 版本文档确认环境变量
```

```python
import torch
import torch_npu

x = torch.randn(128, 64, dtype=torch.float16).npu()
y = torch.randn(128, 64, dtype=torch.float16).npu()
z = torch_npu.npu.add_custom(x, y)  # 具体调用名以注册后的算子名为准
assert torch.allclose(z, (x + y))
```

## 说明

- kernel 按核均分数据块（`GetBlockDim()`/`GetBlockDimCount()`），每块 4096 个 float16
  元素（VEC_CAL_LEN=32 的整数倍），用 `VectorAdd` 向量加法；
- 尾部不足一块时 `DataCopyPad` 补 0 计算，仅写回有效部分，无越界；
- 芯片编译参数：910B(A2) 为 `-mcpu=da_3510`，310P 等芯片请替换；
- `op-build` 参数名随 CANN 版本略有差异，可用 `op-build -h` 确认。
