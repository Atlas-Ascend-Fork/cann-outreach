# scripts 说明

此目录用于存放测试与执行辅助脚本（与 msopgen 生成的标准工程一致）。

常用脚本可包含：

- `cpu_exec.sh`：CPU 仿真执行（需算子工程开启 `ASCENDC_CPU_DEBUG`）
- `sim_exec.sh`：NPU 仿真执行
- `expected_output/`：精度对比的金标数据

当前工程为精简骨架，执行验证建议在 msopgen 生成的完整工程中进行。
