# AddCustom 逐元素加法

两个同形状、非空的二维 ND float16 张量逐元素相加，输出形状及类型保持不变。不支持广播。元素总数上限为 2^32−1，实际容量还受显存限制。按 2048 个元素分块，DataCopyPad 按实际字节数处理尾块。

## 环境与构建

目标为 Linux 上的 Ascend 910B 系列。需配套驱动、CANN Toolkit（支持标准结构体 Tiling、DataCopyPad 与 ACLNN 自定义算子）、msopgen、CMake、G++ 及 Python 3。先加载所安装版本的 set_env.sh。按实际芯片设置 SOC_VERSION，默认 Ascend910B1。

```bash
python3 scripts/static_check.py
SOC_VERSION=Ascend910B1 bash build.sh
```

构建脚本在临时目录生成 msopgen 工程，用本项目的源文件替换模板，再调用模板的 build.sh。临时路径打印在终端中。需使用生成 op_host、op_kernel 和 build.sh 的模板版本。检查生成的安装包，按所在环境的安装规范安装并加载自定义算子环境。

## 验证

将 OP_API_DIR 指向安装后的 op_api 目录，其中应包含 include/aclnn_add_custom.h 和 lib/libcust_opapi.so。ASCEND_HOME_PATH 应指向工具包根目录。

```bash
export OP_API_DIR="$ASCEND_OPP_PATH/vendors/customize/op_api"
bash scripts/verify.sh
```

验证程序在逻辑设备 0 上调用自定义算子，逐元素核对 1×1、3×5、1×2049、8×2048 和 129×2049 的结果。五组均打印 PASS 且退出码为 0 才表示通过。CPU 脚本仅检查结构、分块数学模型和参考值，不能证明 NPU 实现正确。此版本尚未在 CANN 环境编译或上机验证。
