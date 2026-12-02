# Relu 算子

基于 AscendC 框架开发的 Relu(修正线性单元)自定义算子,用于昇腾 AI 处理器。

## 算子规格

| 项目 | 说明 |
| :--- | :--- |
| 算子类型 | Relu |
| 输入 | 1 个:4 维张量,shape 为 [N4, N3, N2, N1] |
| 输出 | 1 个:与输入 shape 相同,`y = max(x, 0)` |
| 数据类型 | float16 |
| Format | ND |
| 计算单元 | AI Core(支持多核并行) |

## 工程结构

```
Relu/
├── build.sh                 # 一键编译脚本
├── CMakeLists.txt           # 编译配置
├── README.md                # 本说明文档
├── scripts/                 # 自定义脚本目录(部署/测试脚本可放这里)
├── op_host/                 # Host 侧实现
│   ├── relu_tiling.h        # Tiling 参数定义(Host/Kernel 共用)
│   └── relu.cpp             # TilingFunc:根据 shape 计算切分参数
└── op_kernel/               # Kernel 侧实现
    └── relu.cpp             # 算子核函数(GM->UB 搬运、Relu 计算、双缓冲)
```

## 实现说明

- **ND 格式**:数据在 GlobalMemory 上连续存储,4 维张量按一维连续区间处理,
  总元素个数 `totalLength = N4 * N3 * N2 * N1`
- **多核并行**:8 个 AI Core 平均切分数据,除不尽的余数由最后一个核处理,
  任意 shape 均能正确处理
- **三级流水**:GlobalMemory -> UB -> 计算 -> UB -> GlobalMemory,
  输入/输出各双缓冲,分块大小受 UB 容量约束(MAX_TILE = 2048)
- **计算接口**:使用 AscendC 向量接口 `Relu(dstLocal, srcLocal, calCount)`,
  自带非对齐尾部处理

## 编译

在已安装 CANN 软件包的 Linux 环境(Linux 服务器/容器)中执行:

```bash
cd Relu
chmod +x build.sh
./build.sh
```

或手动执行:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # CANN 环境
cd Relu
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```

编译产物:

```
build/packages/vendors/customize/op_api/lib/
├── libascendc_customize_kernel_lib.so   # 设备侧算子
└── libascendc_customize_host_lib.so     # Host 侧 Tiling
```

> 提示:`-DCMAKE_BUILD_TYPE=Debug` 会切换到 sim 仿真模式,可在仿真器上调试。

## 运行验证

Host 侧通过 `KernelLaunch`(或样例工程 testcases 中的 `ICPU_RUN_KF`)以算子名
`relu` 调用该算子,Tiling 参数由 Host 侧 TilingFunc 自动计算并传入:

- 输入:x(float16, [N4, N3, N2, N1])
- 输出:y(float16, 与输入同 shape)
- 预期结果:`y = max(x, 0)`,可用 numpy 对照验证
