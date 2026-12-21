# HelloWorld

8 核分别打印 Hello World 和核号，校验时不要求打印顺序。

实测环境为 HiDevLab 昇腾 A2（Ascend910B3），Ubuntu，CANN 9.2.2。先加载 toolkit 的 set_env.sh，确认 ASCEND_HOME_PATH 已设置，npu-smi info 可识别设备。使用 Python 3 和 NumPy。

在本目录运行以下命令。默认用 bisheng 直接编译 main.asc，目标架构为 dav-2201。请保持 USE_CMAKE 未设置，旧版 CMake 流程在此镜像上未跑通。

```bash
bash run.sh
```

脚本检查核号 0 到 7 各出现一次。


真机结果为核号 0 到 7 各打印一次。
