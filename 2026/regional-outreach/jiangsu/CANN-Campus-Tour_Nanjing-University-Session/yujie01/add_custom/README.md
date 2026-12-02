# add_custom 算子工程

`add_custom` 对形状相同的二维连续 ND 张量 `x` 和 `y` 执行逐元素加法，输出 `z = x + y`。三者均为 float16，形状均为 `[N2, N1]`。无广播。Host 负责形状、类型推断与 tiling；Kernel 使用单向量核分块计算，使用 DataCopyPad 按有效长度处理末块。

## 适用环境

工程面向 Linux、Bash、CMake 3.19+、配套 C/C++ 工具链及提供 ASC CMake 包的 CANN 9.x 工具链。默认目标为 Atlas A2（`ascend910b`）。运行验证还需要匹配的昇腾设备、驱动和运行时。项目按 ASC Quick Start 接口编写，尚未进行实机验证。

## 编译与安装

在工程根目录运行。环境脚本路径按本机 CANN 安装位置调整。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh ../add_custom_build
```

构建目录默认位于工程旁边。若 CMake 无法找到 ASC，先使本机 CANN 下包含 ASCConfig.cmake 的目录可由 CMake 找到（例如通过 `ASC_DIR` 环境变量或 `-DASC_DIR=目录` 配置）。

构建后，在构建目录查找并运行生成的算子安装包。按安装提示配置自定义 OPP 路径和动态库搜索路径。

## 验证方法

1. 在接入工程或 ACLNN 调用程序中包含生成的 `aclnn_add_custom.h`，分别为 x、y、z 创建相同二维形状的连续 ND FP16 设备张量。
2. 调用 `aclnnAddCustomGetWorkspaceSize` 和 `aclnnAddCustom`，同步 stream，将输入和输出分别保存为行优先的小端 FP16 原始文件（无文件头）。
3. 建议覆盖 `[1, 1]`、`[2, 16]` 和 `[3, 351]`。最后一例总长度为 1053，包含一个完整分块和一个非对齐尾块。验证脚本需要 Python 3 和 NumPy。

```bash
python3 scripts/verify_output.py 3 351 /path/to/x.bin /path/to/y.bin /path/to/z.bin
```

脚本将每个输出元素与按 float16 舍入的 CPU 加法参考值比较。全部通过时退出码为 0，发生不匹配时报告第一个错误坐标并返回非零值。

## 参考

- [昇腾 Ascend C ACLNN 算子开发快速入门](https://asc.gitcode.com/guide/programming_guide/advanced_programming/aclnn_operator_development/aclnn_quick_start.html)
- [昇腾 DataCopyPad API](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0265.html)
