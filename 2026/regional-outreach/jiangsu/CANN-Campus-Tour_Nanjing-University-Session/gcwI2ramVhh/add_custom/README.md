# add_custom Ascend C 算子

对两个同形状的二维 FP16 ND 张量逐元素相加。输入 `x`、`y` 与输出 `z` 的形状均为 `[N2,N1]`，计算式为 `z = x + y`。

## Host 与 Kernel

`op_host/` 负责形状校验、元素数和核数计算、AscendCL 内存管理以及启动核函数。使用连续 ND 数据，可在运行时改变两个轴的长度。任一轴长度为零时返回空结果并跳过核函数。

`op_kernel/` 按每块 1024 个元素切分张量，最多启动 8 个向量核。每个核使用 `AscendC::Add` 处理分配到的数据块，`DataCopyPad` 搬运有效元素，最后一块可以少于 1024 个元素。工程采用 Ascend C Kernel Launch 直调。

## 编译和验证

目标环境为 Linux、CANN 8.5.0、BiSheng、CMake 3.16 及以上，以及 `dav-2201` 架构的昇腾 NPU，例如 Ascend 910B。按实际安装位置修改 `set_env.sh` 的路径。

在本目录执行以下命令。构建产物保存在源码目录之外。

```bash
source /usr/local/Ascend/cann/set_env.sh
BUILD_DIR="$(mktemp -d)"
bash build.sh "$BUILD_DIR"
bash scripts/verify.sh "$BUILD_DIR/bin/add_custom_demo"
```

可单独运行指定形状的样例。示例使用 NPU 设备 0，生成已知结果的 FP16 输入，逐元素比较输出位型，并检查输出尾部的 16 个保护元素。

```bash
"$BUILD_DIR/bin/add_custom_demo" 33 67
```

验证脚本覆盖空张量、单元素、32 字节对齐前后、多块尾数、多轮分块及非法维度。设备端编译与运行需在带 CANN 及昇腾 NPU 的目标机验证。

[华为 BiSheng 编译文档](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00037.html)
