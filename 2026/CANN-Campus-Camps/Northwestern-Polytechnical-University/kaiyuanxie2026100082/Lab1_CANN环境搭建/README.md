# Lab 1 · CANN 开发环境验证

本次使用 HiDevLab 预装镜像。终端检查记录为 openEuler 24.03（aarch64）、Ascend 910B3、CANN 9.2.2、GCC 12.3.1、CMake 3.31.12 和 Python 3.12.16。

## 运行方法

在已加载 CANN 环境变量的终端进入本目录，执行以下命令。

~~~bash
bash check_env.sh
~~~

脚本检查编译工具、CMake 最低版本和课程列出的 13 个 Python 包，显示 npu-smi 信息，再用 ACL 查询容器可见的 NPU 数量。保留镜像中的 NumPy 2.5.5，不按旧版教程降级。

## 如何判断结果

检查 npu-smi 的 Health 是否为 OK。脚本检测到至少一张可见设备且所有命令执行成功时，最后输出 `[PASS] Lab1 CANN`。实际核函数的编译与执行见 [Lab2 HelloWorld 算子](../Lab2_HelloWorld算子/README.md)。
