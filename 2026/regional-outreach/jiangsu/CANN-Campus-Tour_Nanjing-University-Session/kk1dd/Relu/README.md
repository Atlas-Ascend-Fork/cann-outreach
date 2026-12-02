# Relu 算子

`Relu` 对四维 `float16` ND 张量逐元素计算 `y = max(x, 0)`。输出的形状、数据类型和格式与输入一致。

Host 侧推导输出形状和类型，并根据数据量和可用向量核数量确定启动核数。Kernel 以 2048 个元素为一块，按核分配数据块，使用向量 ReLU 计算。`DataCopyPad` 按有效字节搬运尾块，输出只写回有效元素。

## 编译环境

目标为 Linux 上的 Ascend 910B，使用提供 `ASC` CMake 模块的 CANN Toolkit（参考 CANN 9.0 算子工程接口）、CMake 3.19 及以上版本和 C++17 编译器。运行验证需要可用的 910B 设备，脚本使用设备 0。

在工程根目录执行。按实际安装位置调整 CANN 环境脚本路径。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

默认构建目录是与工程同级的 `Relu-build`，也可用 `bash build.sh /path/to/build` 指定。构建目录中的 `.run` 文件是自定义算子安装包。

## 验证方法

构建成功后执行安装包，再运行验证脚本。使用自定义构建目录时，将相同目录作为 `verify.sh` 的第一个参数。

```bash
bash ../Relu-build/custom_opp_*.run
bash scripts/verify.sh
```

验证程序从 `camp_relu` 自定义算子包加载生成的 aclnn 接口，在设备上执行算子，并将结果与 CPU 逐元素比较。用例覆盖单元素、整块以及多块带非对齐尾部的输入。逐项输出 `PASS` 表示验证通过。

[Ascend C 算子工程构建参考](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00035.html)
