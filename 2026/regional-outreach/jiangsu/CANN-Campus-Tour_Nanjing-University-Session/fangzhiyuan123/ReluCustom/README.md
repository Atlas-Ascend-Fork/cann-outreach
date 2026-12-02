# ReluCustom 算子

基于 AscendC 框架开发的 Relu 算子。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | Relu |
| 输入/输出 | 1 输入（x）、1 输出（y） |
| Shape | 4 维，如 [N4, N3, N2, N1] |
| 数据类型 | float16 |
| 数据格式 | ND |

算子语义：`y = max(x, 0)`（逐元素）。

## 目录结构

```
ReluCustom/
├── op_host/
│   ├── relu_def.cpp          # 算子定义（输入输出、dtype、format 注册）
│   ├── relu_infershape.cpp   # 形状推导：输出 shape = 输入 shape
│   ├── relu_tiling.cpp       # Tiling 实现：按总元素数做多核切分 + UB 分批
│   └── CMakeLists.txt
├── op_kernel/
│   ├── relu.h                # kernel 主体：CopyIn → Compute(Maxs) → CopyOut
│   ├── relu.cpp              # kernel 入口
│   ├── relu_tiling_data.h    # tiling 数据结构
│   ├── relu_tiling_key.h     # 模板 tiling key 定义
│   └── CMakeLists.txt
├── scripts/                  # 验证/部署辅助脚本
├── build.sh                  # 一键编译脚本（默认 ascend910b）
├── CMakeLists.txt            # 顶层 CMake 工程（npu_op_package 打包）
└── README.md
```

## 编译

```bash
bash build.sh            # 默认 ascend910b
bash build.sh -j8        # 指定 8 线程编译
bash build.sh --make_clean
```

需要在已安装 CANN 包的环境（`ASCEND_HOME_PATH` 已配置）中执行，产物为 `build/` 下的 `relucustom*.run` 算子包。

## 实现说明

- **Tiling**：将 4 维 shape 按总元素数拍平处理，按 32B 对齐后在 AI Vector Core 间做大/小核均衡切分；每个核内按 UB 容量分批搬运计算。
- **计算**：使用 AscendC 高阶接口 `Maxs(y, x, 0, count)` 实现 ReLU。
- **数据类型**：仅支持 float16（tiling 阶段校验，非 float16 返回错误）。

## 验证

安装编译产物（`./relucustom*.run`）后，使用 msOpST / aclnn 方式进行单算子调用验证，输入输出 shape 均为 4 维 ND float16。
