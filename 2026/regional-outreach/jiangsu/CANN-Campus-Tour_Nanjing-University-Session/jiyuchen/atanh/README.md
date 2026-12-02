# atanh 自定义算子

基于 **Ascend C** 框架开发的 `Atanh` 算子（framework-launch 标准工程结构）。

## 算子定义

| 项目 | 说明 |
|------|------|
| 名称 | `Atanh` |
| 功能 | z = atanh(x)，单输入单输出，逐元素反双曲正切 |
| shape | 4 维，如 [N4, N3, N2, N1]，示例 [2, 4, 8, 128] |
| 数据类型 | float16 |
| Format | ND |
| 定义域 | 输入值须在 (-1, 1) 内 |

## 目录结构

```
atanh_op/
├── op_host/                 # 主机侧: 算子定义、shape 推导、tiling
│   ├── atanh.cpp            # InferShape / TilingFunc / REGISTER_OP
│   └── atanh_tiling.h       # Tiling 数据结构
├── op_kernel/               # 设备侧: Ascend C kernel
│   └── atanh.cpp            # KernelAtanh (CopyIn -> Atanh -> CopyOut)
├── scripts/
│   ├── gen_data.py          # 生成输入数据 data/input_x.bin
│   └── verify_result.py     # 与 numpy 参考值比对
├── build.sh                 # 编译入口
├── CMakeLists.txt
└── README.md
```

## 编译与运行

```bash
# 1. 配置 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2. 编译 (SOC 版本按实际硬件选择)
bash build.sh Ascend910B1      # 或 Ascend310B1 / Ascend910A

# 产物: out/atanh_host.so (算子定义), out/atanh.o (设备算子)
```

## 实现说明

- **并行策略**：主机侧 Tiling 按 8 个 AI Core 均分总元素数，每 core 内再分 `TILE_NUM=8` 块，双缓冲（BUFFER_NUM=2）实现搬运与计算流水。
- **Tiling 下发**：op_host 通过 `AtanhTilingData`（totalLength / tileNum）打包，op_kernel 通过 `GET_TILING_DATA` 解析。
- **注册**：op_host 末尾用 `REGISTER_OP(Atanh)` 声明输入/输出、数据类型与 ND 格式，并绑定 InferShape 与 Tiling 回调。
- 4D ND 格式按总元素数 `TOTAL = N4*N3*N2*N1` 一维展开处理。

## 注意事项

- CMakeLists 中 ccec 编译参数基于 CANN 7.x 样例模板，不同版本请对照本地 CANN 样例（`samples/cann/operator`）微调。
- op_host 动态库的部署（如放入 `ops/built-in` 或通过自定义算子包安装）参考官方《Ascend C 算子开发指南》的 framework-launch 章节。
