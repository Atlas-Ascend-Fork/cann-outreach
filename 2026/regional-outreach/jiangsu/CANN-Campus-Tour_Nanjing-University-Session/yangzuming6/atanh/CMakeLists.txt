# Atanh 自定义算子工程
#
# 本工程通过 build.sh 编译：
#   1. msopgen 依据 atanh.json 生成标准脚手架（含完整 CMakeLists.txt）
#   2. 覆盖 op_host / op_kernel 为本目录的自研实现
#   3. 调用脚手架自带的 build.sh 完成编译
#
# 因此本目录无需手写 CMakeLists.txt，直接执行：
#   source /usr/local/Ascend/ascend-toolkit/set_env.bash
#   bash build.sh
#
# 产出:
#   build_out/build_out/custom_opp_*.run   # 算子运行包
#
# 目录结构:
#   atanh.json          算子原型（输入 x / 输出 y, fp16, ND）
#   op_host/atanh.cpp        算子注册 + InferShape + Tiling
#   op_host/atanh_tiling.h   TilingData 定义
#   op_kernel/atanh.cpp      AscendC 核函数
cmake_minimum_required(VERSION 3.5.1)
project(atanh_placeholder LANGUAGES CXX)
