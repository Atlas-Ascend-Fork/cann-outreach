# Lab 2 · HelloWorld 算子

基于华为人才在线 Ascend C 课程配套工程。在 HiDevLab 的 Ascend 910B3 上，通过 KernelLaunch 启动 8 个 Block，每个 Block 打印一次问候语。

## 复现方法

在已加载 CANN 9.2.2 环境变量的终端中，进入本文件所在目录后执行以下命令。也可以从其他目录指定脚本路径运行。脚本只清理自身所在目录下的 `build`，重新编译后将运行输出保存到同目录的 `output_msg.txt`。

~~~bash
bash run.sh -v Ascend910B3
~~~

run.sh 会将芯片型号和 CANN 安装路径传入 CMakeLists.txt。main.cpp 负责主机端调用，hello_world.cpp 实现设备端核函数。

## 实测输出节选

~~~text
[AIV Block 0/8] Hello World!!!
[AIV Block 7/8] Hello World!!!
~~~

原工程运行时，编号 0 到 7 各出现一次。检查时按编号核对，不依赖打印顺序。脚本默认型号已从 Ascend910B2 调整为 Ascend910B3，与本次实验设备一致。
