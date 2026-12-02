# add_custom 算子

基于 Ascend C 实现的逐元素加法自定义算子：`z = x + y`。

## 算子规格

| 项目 | 说明 |
|---|---|
| 算子名称 | add_custom（注册名 AddCustom） |
| 数学公式 | z = x + y |
| 输入 | x、y：float16 张量 |
| 输出 | z：float16 张量，shape 与 x 相同 |
| Shape | 2 维 [N1, N2] |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # 算子定义（OpDef 注册）
│   ├── add_custom_tiling.h     # Tiling 结构体（kernel 侧使用）
│   └── add_custom_tiling.cpp   # InferShape + Tiling 计算
├── op_kernel/
│   └── add_custom_kernel.cpp   # Kernel 实现（双缓冲三级流水）
├── scripts/
│   └── ops_ini/AddCustom.ini   # 算子描述文件
├── build.sh                    # 编译入口脚本
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 编译

在装有 CANN Toolkit（≥ 8.0）的昇腾环境下执行：

```bash
bash build.sh -v Ascend910B4
# 芯片型号按实际选择：Ascend910B1/B2/B3/B4、Ascend310P1 等
```

编译产物在 `build_out/` 目录下。

## 部署

```bash
# 将编译生成的算子包部署到 CANN 目录
cd build_out
./custom_opp_<版本>.run --install-path=$HOME/Ascend
# 或直接拷贝 packages 目录到 $HOME/Ascend/ascend-toolkit/<版本>/
```

## 验证

调用示例（Python + AscendCL / torch_npu）：

```python
import torch, torch_npu, custom_ops
x = torch.randn(8192, 1024, dtype=torch.float16).npu()
y = torch.randn(8192, 1024, dtype=torch.float16).npu()
z = custom_ops.add_custom(x, y)
print(torch.allclose(z, x + y))   # True
```

## 实现说明

- **Tiling**：数据按 `coreNum × 1024` 向上对齐后均分到各 AI Core；
- **流水**：CopyIn → Compute → CopyOut 三级流水，Double Buffer（BUFFER_NUM=2）提升吞吐；
- **指令**：核内使用 `Add` 向量加法指令，输入输出通过 `LocalTensor` 经 `DataCopy` 搬运。
