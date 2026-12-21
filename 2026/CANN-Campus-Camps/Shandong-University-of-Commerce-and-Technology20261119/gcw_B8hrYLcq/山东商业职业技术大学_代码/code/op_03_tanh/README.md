# op_03_tanh

提交团队：山东商业职业技术大学
提交者：gcw_B8hrYLcq

## 算子实现介绍

实现逐元素双曲正切算子 `y = tanh(x)`，支持 float32 与 float16，工程包含 host tiling、kernel、aclnn 调用示例与 UT。

### 计算方案

采用指数形式避免直接调用超越函数带来的精度与性能问题：

```
tanh(x) = 1 - 2 / (exp(2x) + 1)
```

float16 输入先 `Cast` 到 float32，在 float32 上完成 `Muls → Exp → Adds → Div` 全流程，再 `Cast` 回原 dtype，兼顾精度与溢出安全。

### Host 侧（`op_host/`）

- `tanh_def.cpp`：声明输入 `x`、输出 `y`，数据类型 `DT_FLOAT` / `DT_FLOAT16`。
- `tanh_tiling.cpp`：按 `MIN_ELE_PER_CORE = 2048` 先收缩实际使用核数，再按 32B 对齐计算 `blockFactor`；根据 UB 容量与每元素占用（4 份输入输出 + 2 份 float 临时）计算 `ubFactor`；按 dtype 设置 tilingKey。
- `tanh_infershape.cpp`：输出形状与输入一致。

### Kernel 侧（`op_kernel/`）

- `Tanh<T>` 类负责 `Init/Process/CopyIn/Compute/CopyOut`，按核偏移切分 GM，单缓冲 `TQue` + `TBuf` 临时空间。
- 尾部数据按 `currentNum` 精确搬运，避免越界读写。

## 编译与运行

```bash
bash build.sh        # 编译并打包自定义算子
bash build.sh -u     # 运行 UT（CPU 侧，无需 NPU）
bash build.sh -e     # 运行 aclnn 示例（需要 NPU）
```

示例数据由 `samples/sample.py` 生成，`samples/reference.py` 提供 numpy 参考结果，`samples/case.json` 描述用例形状与精度容差。