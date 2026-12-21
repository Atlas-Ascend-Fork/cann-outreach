# add_custom 逐元素加法

输入 x、y 为同形的二维 ND 张量 [N2, N1]，数据类型为 float16。输出 z 的形状和类型与输入相同，z[i,j] = x[i,j] + y[i,j]。不支持广播、空张量或超过 2^32 − 1 个元素的输入。

## 实现

Host 检查形状并传递元素总数。Ascend C 内核使用一个核，按行优先顺序每次计算最多 8192 个元素。两个输入队列和一个输出队列均采用双缓冲，末块使用 DataCopyPad 按实际字节数搬运。

## 编译

目标环境为 Linux、Ascend 910B1、带 msopgen 和 Ascend C 编译工具的 CANN Toolkit、CMake 3.16 以上及 Bash。先加载本机 Toolkit 的 set_env.sh，确保 msopgen 在 PATH 中。在工程根目录运行

```bash
bash build.sh ../build-add-custom
```

CMake 使用 scripts/add_custom.json 生成 CANN 工程，再将 op_host 和 op_kernel 的实现复制到生成目录。安装包在生成工程 AddCustom 的构建输出目录中查找。生成目录应独立于源码目录。

## 验证

需要 Python 3 和 NumPy。先生成 3 × 2731 的输入，覆盖一个完整分块和一个只含一个元素的尾块。

```bash
python3 scripts/generate.py ../case 3 2731
```

安装构建产生的自定义算子包，加载厂商环境。用设备端算子调用程序按 [3,2731]、ND、float16 读取 ../case/x.bin 和 ../case/y.bin，调用 AddCustom，将输出以连续小端 float16 写入 ../case/z.bin。调用程序由运行环境提供，验证脚本只比对输出。

```bash
python3 scripts/verify.py ../case
```

输入取自 1/32 的整数倍，加法结果可用 float16 精确表示。脚本逐项比较设备输出和 NumPy 结果。可另用 [1,1] 和 [64,128] 检查短输入与整块输入。
