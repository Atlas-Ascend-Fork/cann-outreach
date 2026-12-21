# Lab4_SinhTBuf

float32 ND，8 × 2048 个数，用额外的 TBuf 保存负指数。

实测环境为 HiDevLab 昇腾 A2（Ascend910B3），Ubuntu，CANN 9.2.2。先加载 toolkit 的 set_env.sh，确认 ASCEND_HOME_PATH 已设置，npu-smi info 可识别设备。使用 Python 3 和 NumPy。

在本目录运行以下命令。默认用 bisheng 直接编译 main.asc，目标架构为 dav-2201。请保持 USE_CMAKE 未设置，旧版 CMake 流程在此镜像上未跑通。

```bash
bash run.sh
```

脚本生成固定种子输入，编译调用核函数并以 NumPy 比对 output.bin。相对容差 1e-5，绝对容差 1e-6。


真机结果为最大绝对误差 0.00063236102，满足容差。
