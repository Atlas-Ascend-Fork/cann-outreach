# op_01_sub

提交团队：山东商业职业技术大学
提交者：gcw_B8hrYLcq

## 算子实现介绍

实现逐元素减法算子 `z = x - y`，输入输出形状一致（默认 `[8, 2048]` float32）。

- `kernel.asc`：核函数实现。按核数切分 GM 偏移，单核内再按 `tileNum × BUFFER_NUM` 分块，`CopyIn → Compute → CopyOut` 三段式流水，核心计算接口为 `AscendC::Sub`。
- `main.asc`：ACL 侧驱动，负责申请 Device 内存、加载 `input/x.bin`、`input/y.bin`，启动核函数并保存 `output/z.bin`。
- `sample.py`：生成随机测试数据，并按 `reference.py` 计算 golden 结果做误差校验。
- `reference.py`：numpy 参考实现，用于生成 golden 数据。

## 编译与运行

```bash
pip install -r requirements.txt
bash run.sh npu      # 或 bash run.sh cpu
```

要求已执行 CANN 的 `set_env.sh`。脚本参数说明：`bash run.sh [npu|cpu]`，可通过环境变量 `DEVICE_ID`、`BUILD_JOBS`、`NPU_ARCH` 调整运行设备、编译并发与目标架构。