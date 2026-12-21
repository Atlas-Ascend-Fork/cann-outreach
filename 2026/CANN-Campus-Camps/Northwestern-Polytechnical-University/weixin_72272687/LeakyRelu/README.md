# LeakyRelu

固定 float32 ND 输入 [8,200,1024]，a 为单元素张量，取 0.1。8 核计算，每核分 100 块。

实测环境为 HiDevLab 昇腾 A2（Ascend910B3），Ubuntu，CANN 9.2.2。先加载 toolkit 的 set_env.sh，确认 ASCEND_HOME_PATH 已设置，npu-smi info 可识别设备。使用 Python 3 和 NumPy。

使用 msopgen、CMake 和 g++ 构建。整网推理使用 torch 2.7.1、torch_npu 2.7.1.post4 和 NumPy 1.x。仅验证了固定形状的前向推理。

1. 在本目录执行 `bash build.sh`。脚本根据 op.json 创建 generated，替换 Host、Tiling 和 Kernel 源码，开启二进制编译并打印安装包路径。
2. 核对安装包路径和厂商名。用该包的 --help 检查安装参数，将自建包安装到独立的用户可写目录，例如 `bash <实际生成的安装包.run> --install-path="$HOME/lab_opp"`。避免覆盖已有同名算子。
3. 找到实际安装的 vendors/lab_leaky，将其绝对路径赋给 VENDOR_DIR 并 export。确认 op_api/include 下有 aclnn_leaky_relu_custom.h，op_api/lib 下有 libcust_opapi.so。
4. 执行 `bash run.sh single` 可单独验证 ACLNN。执行 `bash run.sh`，编译调用 ACLNN 的桥接库，运行单算子和整网对照。network.py 只替换网络的第二层，不改变其余权重。检查终端中的网络误差和 NumPy 校验结果。

若目标不是 910B 系列，需要同步调整 host.cpp 的 AddConfig 和构建参数。


实测单算子 1,638,400 个数的最大绝对误差为 0。网络输出形状为 (8, 200, 10)，替换前后最大绝对误差为 0。
