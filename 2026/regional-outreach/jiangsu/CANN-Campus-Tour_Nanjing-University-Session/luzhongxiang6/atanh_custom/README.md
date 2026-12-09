# atanh 自定义算子工程

基于 AscendC 框架开发的 atanh 算子。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | atanh |
| 输入 | x：1 个，float16，ND，4 维 [N4, N3, N2, N1] |
| 输出 | y：1 个，float16，ND，shape 与输入一致 |
| 计算公式 | y = atanh(x) = 0.5 * ln((1 + x) / (1 - x)) |

## 目录结构

```
atanh_custom/
├── op_host/
│   ├── atanh.cpp          # 算子原型注册、shape/dtype 推导、tiling 实现
│   └── atanh_tiling.h     # tiling 结构体定义（REGISTER_TILING_DATA_CLASS）
├── op_kernel/
│   └── atanh.cpp          # AscendC Kernel 实现（double buffer + 分块循环）
├── CMakeLists.txt
└── README.md
```

## 实现说明

- **Kernel 侧**：多核并行，每个核处理 `totalLength / coreNum` 个元素；单次循环最多处理
  16384 个元素，使用 double buffer（BUFFER_NUM=2）做 GM->UB->GM 的流水搬运；
  核心计算直接调用 AscendC 的 `Atanh` 接口。
- **Host 侧**：`InferShapeForAtanh` 校验输入必须是 4 维并令输出 shape 等于输入 shape；
  `InferDataTypeForAtanh` 校验 dtype 为 float16；tiling 函数按输入元素总数分配核数并
  写入 `AtanhTilingData`（totalLength、tileLength）。

## 构建

将本工程放入 CANN 自定义算子构建环境后编译：

```bash
bash build.sh   # 或使用 CANN 工程的 CMake 流程
```

## 验证

1. 使用 msopst 或 acl 单算子调用方式，构造 4 维 float16 ND 输入（元素范围 (-1, 1)）。
2. 对比 `0.5 * log((1+x)/(1-x))` 的 numpy 参考结果，误差应满足 float16 精度要求。
