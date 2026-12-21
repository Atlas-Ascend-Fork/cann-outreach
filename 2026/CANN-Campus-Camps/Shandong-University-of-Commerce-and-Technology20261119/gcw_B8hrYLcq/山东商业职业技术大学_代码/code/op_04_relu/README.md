# op_04_relu

提交团队：山东商业职业技术大学
提交者：gcw_B8hrYLcq

## 算子实现介绍

实现逐元素激活算子 `y = max(0, x)`，支持 float32 与 float16，工程包含 host tiling、kernel、aclnn 调用示例与 UT。

### Kernel 侧（`op_kernel/relu.h`）

- `Relu<T>` 按 `blockFactor` 计算本核 GM 起始偏移与处理长度，越界核直接返回，避免空跑。
- 采用 `TQue` 双缓冲，`AscendC::Relu` 完成核心计算。
- 关键点：块内元素数按 32B 对齐判断。整块对齐时走 `DataCopy` 快速路径；尾块不对齐时改用 `DataCopyExtParams` + `DataCopyPad`，避免非对齐搬运导致的越界或数据错误。
- 单次 UB 处理量 `ubLength_` 取 `ubFactor` 与剩余长度的较小值，循环次数向上取整。

### Host 侧（`op_host/`）

- `relu_def.cpp`：声明输入 `x`、输出 `y`，数据类型 `DT_FLOAT` / `DT_FLOAT16`。
- `relu_tiling.cpp`：按 UB 容量与双缓冲占用（`typeSize × BUFFER_NUM × 2`）计算 `ubFactor`，根据 `totalNum / ubFactor` 收缩实际使用核数；`blockFactor` 按 32B 对齐，`totalNum == 0` 时走空张量分支。
- `relu_infershape.cpp`：输出形状与输入一致。

## 编译与运行

```bash
bash build.sh        # 编译并打包自定义算子
bash build.sh -u     # 运行 UT（CPU 侧，无需 NPU）
bash build.sh -e     # 运行 aclnn 示例（需要 NPU）
```

示例数据由 `samples/sample.py` 生成，`samples/reference.py` 提供 numpy 参考结果（`np.maximum(0, x)`），`samples/case.json` 描述用例形状与精度容差。