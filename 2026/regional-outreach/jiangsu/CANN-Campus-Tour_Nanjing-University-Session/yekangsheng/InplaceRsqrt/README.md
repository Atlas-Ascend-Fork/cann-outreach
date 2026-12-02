# InplaceRsqrt 原位算子 (AscendC)

对输入张量按元素原位计算 `y = 1/sqrt(x)`，结果直接覆盖输入张量内存。

- 数据类型：`float16`
- Format：`ND`
- Shape：4 维 `[N4, N3, N2, N1]`
- 实现：AscendC 高阶向量 API `Rsqrt`（底层对应 `vrsqrt` 向量指令），双缓冲流水 + 多核分块，全程向量化，无标量循环

## 目录结构

```
InplaceRsqrt/
├── op_host/
│   ├── inplace_rsqrt.cpp            # 算子注册、shape/dtype 推导、tiling
│   └── inplace_rsqrt_tiling.h       # host/kernel 共享 TilingData 结构
├── op_kernel/
│   └── inplace_rsqrt.cpp            # AscendC kernel（原位读写）
├── scripts/
│   ├── build_kernel.sh              # kernel 单文件编译（CMake 调用）
│   ├── gen_data.py                  # 生成测试数据
│   └── verify_result.py             # 结果校验
├── build.sh                         # 一键编译脚本
├── CMakeLists.txt
└── README.md
```

## 编译命令

```bash
# 1. 进入算子目录，配置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 一键编译（默认 ascend910b，可传参指定芯片型号）
bash build.sh                     # 等价于 bash build.sh ascend910b
# bash build.sh ascend310b       # 其他芯片型号

# 产物：
#   build_out/libinplace_rsqrt.so        host 侧算子注册库
#   build_out/op_kernel/inplace_rsqrt.o  kernel 产物
```

## 运行验证

```bash
cd InplaceRsqrt
python3 scripts/gen_data.py 4 4 4 4 ./data      # 生成 [4,4,4,4] float16 输入
cp data/input_self.bin data/input_backup.bin    # 备份原始输入用于校验
# ... 在执行侧加载算子对 input_self.bin 原位执行 InplaceRsqrt ...
python3 scripts/verify_result.py ./data         # 与 1/sqrt(x) 对比
```

## 设计说明

| 关键点 | 说明 |
| --- | --- |
| 原位语义 | kernel 只持有输入 `self` 的 GM 地址，读入 UB 计算后写回同一 GM 地址，直接覆盖输入 |
| 向量化 | 使用高阶 API `Rsqrt(dst, src, count)` 批量计算，底层映射 `vrsqrt` 向量指令 |
| 多核并行 | host tiling 按元素总数与 AI Vector 核数计算 `blockDim`，每核处理 `blockLength` |
| 双缓冲 | kernel 内按 `tileLength` 分块，`VECIN/VECOUT` 各 2 级流水队列 |
| 尾块处理 | 尾块用 `DataCopyPad` 按实际字节数搬运，保证不越界读写 |
| shape 约束 | InferShape 校验固定 4 维；InferDataType 校验仅 `float16` |

## Tiling 布局

```
totalLength = N4*N3*N2*N1
+------------+------------+-----+------------+
| core0      | core1      | ... | coreK-1    |  每核 blockLength 元素(32B 对齐)
|  tile x N  |  tile x N  | ... |  tile x N  |  每核内 tileLength 分块 x tileNum
+------------+------------+-----+------------+
```

TilingData 字段（`inplace_rsqrt_tiling.h`）：`totalLength` / `blockLength` / `tileLength` / `tileNum`。
