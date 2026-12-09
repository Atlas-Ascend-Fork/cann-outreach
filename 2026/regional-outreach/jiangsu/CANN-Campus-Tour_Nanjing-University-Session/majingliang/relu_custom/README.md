# relu_custom 算子工程

基于 Ascend C 框架开发的 Relu 自定义算子（ACLNN 算子工程结构）。

## 算子说明

- 功能：按元素做线性整流 `z = max(x, 0)`，负值置 0，非负值原样输出
- 输入：`x`，4维张量 `[N4, N3, N2, N1]`，float16，ND
- 输出：`z`，shape/dtype 与输入相同，float16，ND

## 工程结构

```
relu_custom/
├── op_host/
│   └── relu_custom.cpp        # Host侧：Tiling函数、Shape/Dtype推导、算子原型注册
├── op_kernel/
│   ├── relu_custom.cpp        # Kernel侧：核函数（CopyIn→Compute→CopyOut流水）
│   └── relu_custom_tiling.h   # Tiling结构体（Host/Kernel共用）
├── scripts/
│   └── README.md              # 脚本说明
├── build.sh                   # 编译入口
├── CMakeLists.txt             # CMake工程配置
└── README.md
```

## 编译

```bash
# 默认型号 ascend910b
bash build.sh

# 指定型号与CANN路径
bash build.sh ascend910b /usr/local/Ascend/ascend-toolkit/latest
```

## 注意

- `op_host/relu_custom.cpp` 中 `AddConfig("ascend910b")` 需按实际AI处理器型号修改
- 完整工程（含打包 `.run`、ST测试等）推荐使用 `msopgen` 生成模板后，将本工程 `op_host/`、`op_kernel/` 下的文件复制进去
