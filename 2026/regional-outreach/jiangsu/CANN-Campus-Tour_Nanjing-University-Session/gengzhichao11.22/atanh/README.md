# atanh 自定义算子（AscendC）

## 算子规格
| 项目 | 说明 |
|------|------|
| 算子名称 | atanh |
| 输入/输出 | 1 输入（x）、1 输出（y），shape 相同 |
| Shape | 4 维 [N4, N3, N2, N1] |
| 数据类型 | float16 |
| 数据格式 | ND |
| 计算公式 | y = atanh(x) = 0.5 * ln((1 + x) / (1 - x)) |

## 工程结构
```
atanh/
├── op_host/
│   ├── atanh_custom.cpp        # host 侧：算子注册、shape/dtype 推导、Tiling
│   └── atanh_custom_tiling.h   # TilingData 结构定义
├── op_kernel/
│   └── atanh_custom.cpp        # kernel 侧：AscendC 核函数实现
├── CMakeLists.txt
└── build.sh
```

## 实现说明
- kernel 侧使用 AscendC 流水（TPipe + 双缓冲），按 TILE_LENGTH=8192 分块搬运到 Local Memory，
  通过 `Add`/`Sub`/`Div`/`Ln`/`Mul` 向量指令组合实现 atanh。
- host 侧完成注册：输入输出均为 float16；shape 推导 y = x；Tiling 按可用 AI Core 数设置 BlockDim，
  总元素数 N4*N3*N2*N1 写入 TilingData 传给 kernel。
- 输入需满足 |x| < 1（数学定义域），越界值的行为未定义，必要时可在 kernel 中加 clamp。

## 构建与运行
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh
```

> 说明：实际部署建议用 `msopgen` 生成的标准工程（含 CMakePresets.json、算子原型 json 等），
> 将本工程 op_host / op_kernel 下源码拷入对应目录即可。调用侧通过 aclnn 接口或
> MindStudio 精度对比工具（msSanitizer / aclnn 验证工程）进行验证。
