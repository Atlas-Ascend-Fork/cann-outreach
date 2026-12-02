\# Atanh AscendC 自定义算子

作者：Qinshuda

算子功能：逐元素计算反双曲正切 atanh(x)

\- 输入输出：1输入1输出，ND通用格式，支持4维 \[N4,N3,N2,N1]

\- 数据类型：float16

\- 支持芯片：Ascend950

\## 编译命令

```bash

source ${ASCEND\_TOOLKIT\_PATH}/set\_env.sh

mkdir build \&\& cd build

cmake ..

make -j



