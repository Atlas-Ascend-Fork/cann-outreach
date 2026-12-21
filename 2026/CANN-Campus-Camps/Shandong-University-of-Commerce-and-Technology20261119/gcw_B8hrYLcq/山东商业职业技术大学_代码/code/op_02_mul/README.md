# op_02_mul

提交团队：山东商业职业技术大学
提交者：gcw_B8hrYLcq

## 算子实现介绍

实现逐元素乘法算子 `z = x * y`，支持 float32 与 float16，采用自定义算子工程（`op_host` + `op_kernel`）形式组织。

### Host 侧（`op_host/mul.cpp`）

- 通过 `PlatformAscendC` 获取 AIV 核数，按 32B 对齐计算 `totalLengthAligned`。
- 采用多核均分策略：`blockLength = totalLengthAligned / coreNum`，再对 `blockLength` 做 32B 对齐。
- 单核内固定切 8 块（`tileNum = 8`），`tileLength` 同样按 32B 对齐，写入 `MulTilingData` 并设置 `SetBlockDim`。
- `OpDef` 声明 `x`、`y`、`z` 三个 ND 张量，数据类型覆盖 `DT_FLOAT` 与 `DT_FLOAT16`，通过 `ASCENDC_TPL_SEL_PARAM` 按 dtype 选择模板实例。

### Kernel 侧（`op_kernel/mul.cpp`）

- `KernelMul<DT_X>` 按 `blockLength` 取本核 GM 偏移，`TQue` 双缓冲搬入 `x`、`y`。
- 核心计算调用 `AscendC::Mul`，结果经 `CopyOut` 写回 GM。
- 通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` 读取 tiling 参数，避免 host 与 kernel 结构体定义漂移。

## 编译

```bash
mkdir -p build && cd build
cmake .. -DASCEND_COMPUTE_UNIT=ascend910b -DCANNJUDGE_COMPILE_JOBS=4
cmake --build . --target all --parallel 4
```

要求已执行 CANN 的 `set_env.sh`，并确保 `ASCEND_HOME_PATH` 指向本机 CANN 安装目录。