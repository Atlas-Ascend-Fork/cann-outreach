# InplaceRsqrt 算子（Ascend C，原位计算）

## 1. 算子定义

| 项 | 说明 |
| --- | --- |
| 算子名称 | `InplaceRsqrt` |
| 功能 | 原位计算 `1/sqrt(x)`，结果覆盖输入张量 `self` |
| 数学公式 | `self = 1 / sqrt(self)`（等价 `self = self^(-1/2)`） |
| 输入 | `self`：float16，Format=ND，4 维 `[N4, N3, N2, N1]`（支持动态 shape） |
| 输出 | `out`：float16，Format=ND，shape/dtype 与 `self` 一致；调用时与 `self` 传同一个张量即为严格原地 |
| 计算方式 | 向量指令 `Rsqrt`（vrsqrt），按核切分 + 双缓冲 Tile 流水，无标量循环 |

## 2. 目录结构

```text
ChenZhang2005/
├── CMakeLists.txt
├── build.sh                       # 一键编译
├── op_host/
│   ├── CMakeLists.txt
│   └── inplace_rsqrt.cpp          # OpDef 原型、InferShape/InferDataType、TilingFunc
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── inplace_rsqrt.cpp          # Kernel：搬入 → vrsqrt → 原地写回
│   ├── inplace_rsqrt_tiling.h     # Tiling 结构体（host/kernel 共用）
│   └── tiling_key_inplace_rsqrt.h # TilingKey 模板声明（float16）
├── scripts/
│   ├── gen_data.py                # 造数据 + golden
│   └── verify_result.py           # 精度比对
└── README.md
```

## 3. 环境要求

- CANN 8.0 及以上（工程使用 `find_package(ASC)` 与 `npu_op_*` 系列 CMake 接口）
- 昇腾 910B（`ASCEND_COMPUTE_UNIT=ascend910b`）
- Python 3.8+（仅测试脚本需要，依赖 numpy）

## 4. 编译命令

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd ChenZhang2005
bash build.sh
```

`build.sh` 内部等价于：

```bash
cmake -S . -B build -DASCEND_COMPUTE_UNIT=ascend910b -DCMAKE_PREFIX_PATH=$ASCEND_HOME_PATH
cmake --build build -j8
```

编译产物在 `build/` 下（算子包 `custom_opp_*.run`，算子原型与 aclnn 头文件在 `build/autogen`），
安装到当前 CANN 环境：

```bash
cd build && ./custom_opp_*.run --install
```

## 5. 测试与精度校验

```bash
# 1. 造数据：默认 shape 2,3,16,32；输入取 (0.25, 4.0) 的正数区间
python3 scripts/gen_data.py --shape 2,3,16,32 --out .

# 2. 调算子（aclnn，接口见 build/autogen/aclnn_inplace_rsqrt.h）
#    aclnnInplaceRsqrtGetWorkspaceSize(self, out, &workspaceSize, &executor)
#    aclnnInplaceRsqrt(workspace, workspaceSize, executor, stream)
#    原地调用：把 self 同时作为 out 传入，算子跑完后 self 被覆盖

# 3. 比对
python3 scripts/verify_result.py --shape 2,3,16,32 --dir .
```

`verify_result.py` 以 `atol=1e-3, rtol=1e-2` 判定（fp16 尾数 10bit，倒数平方根结果跨度大，
相对误差放宽到 1e-2），打印 `[PASS] InplaceRsqrt 结果校验通过` 即通过。

## 6. 实现要点

1. **原位语义**：Kernel 无条件把结果写回 `self` 的 GM 地址；只有当框架传入的 `out`
   与 `self` 不是同一块显存时，才额外补写一份 `out`，两种调用方式都不会算错。
2. **向量化**：`AscendC::Rsqrt(resLocal, selfLocal, len)` 一条指令完成整块 `1/sqrt`，
   对应底层 `vrsqrt`；无标量 for 循环。
3. **按核切分**：`totalLength / blockDim` 均分，余数交给最后一个核，任意 shape 不重不漏。
4. **双缓冲流水**：`BUFFER_NUM = 2`，`CopyIn / Compute / CopyOut` 由 `TQue` 自动插同步，
   搬运与计算重叠。
5. **尾块安全**：Tile 长度由 host 按 16KB UB 计算，最后一块可能不满 32B，
   统一用 `DataCopyPad` 搬运，不越界。
6. **Shape/DataType 推导**：`InferShape` 复制输入 shape，`InferDataType` 输出跟随输入，
   4 维 `[N4,N3,N2,N1]` 动态 shape 可用。

## 7. 边界说明

- `1/sqrt(x)` 要求 `x > 0`；`x = 0` 得到 `inf`、`x < 0` 得到 `nan`，由硬件指令语义决定，
  算子不做额外钳位（与 CANN 内置 `Rsqrt` 行为一致）。
- 若当前 CANN 版本没有 `Rsqrt` 接口，可按 `op_kernel/inplace_rsqrt.cpp` 中注释改为
  `Sqrt` + `Reciprocal` 两段等价实现。
