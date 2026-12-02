# atanh_custom 算子（Ascend C）

对单个 float16、ND 格式的四维张量 `[N4, N3, N2, N1]` 逐元素求反双曲正切：`z = atanh(x)`。

数学定义：`z = atanh(x) = 0.5 * ln((1 + x) / (1 - x))`，定义域 `(-1, 1)`。

## 工程结构

```
atanh_custom/
├── atanh_custom_tiling.h      # tiling 数据结构定义
├── atanh_custom.cpp           # 算子定义（输入/输出/属性注册）
├── main.cpp                   # host 侧主程序（数据准备、kernel 调用、结果校验）
├── kernel/
│   └── KernelAtanhCustom.cpp  # Ascend C 设备侧核函数
└── build.sh                   # 编译脚本
```

## 编译命令

依赖 CANN Toolkit（含 ccec 编译器）。先配置环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

一键编译：

```bash
chmod +x build.sh
./build.sh
```

等价的手动编译命令：

```bash
# 1. 编译设备侧 kernel
ccec -I. -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/include/tiling \
    -std=c++17 --backend=CCE_CPU \
    kernel/KernelAtanhCustom.cpp -o build/atanh_custom.o

# 2. 编译 host 主程序并链接
ccec -I. -I${ASCEND_HOME_PATH}/include -std=c++17 \
    main.cpp build/atanh_custom.o \
    -L${ASCEND_HOME_PATH}/lib64 -lascendcl -lstdc++ \
    -o build/atanh_custom
```

## 运行

```bash
./build/atanh_custom
```

程序默认以 shape `[2, 2, 2, 512]`（N4=2, N3=2, N2=2, N1=512）、单核（BLOCK_DIM=1）执行，
输入取 `(-0.98, 0.98)` 区间，输出 `z = atanh(x)` 的逐元素校验结果（容差 1e-2）；
如需修改 shape 或核数，调整 `main.cpp` 顶部的 `N4 / N3 / N2 / N1 / BLOCK_DIM` 常量即可
（注意：元素总数需能被 `BLOCK_DIM * 4096` 整除，以保证按 TILE 分片无余数）。
