# add_custom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：**z = x + y**。

- 算子名称：`add_custom`
- Shape：2 维 `[N2, N1]`
- 数据类型：`float16`
- 数据格式：`ND`
- 框架：Ascend C（CANN >= 7.0，目标芯片 ascend910b，可按需在 `op_host/add_custom.cpp` 中修改 `AddConfig`）

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # OpDef 注册 + Tiling 函数
│   └── add_custom_tiling.h     # Tiling 参数结构（Host/Kernel 共用内存布局）
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧实现（CopyIn->Compute->CopyOut，双缓冲）
├── test/
│   └── main.cpp                # CPU 域调试入口（[8, 2048] 全量校验）
├── scripts/
│   ├── build.sh                # 一键构建（cpu / npu / clean）
│   ├── gen_data.py             # 生成 float16 测试数据与 golden 数据
│   └── verify_result.py        # 算子输出与 golden 的精度对比
├── CMakeLists.txt              # 顶层聚合构建
```

## 实现要点

1. **Kernel 侧**（`op_kernel/add_custom.cpp`）
   - `Init`：设置 GM 地址、按 `GetBlockNum()` 做多核切分，`InitBuffer` 分配双缓冲（`BUFFER_NUM = 2`）。
   - `Process`：循环执行 `CopyIn`（GM→Local）、`Compute`（`Add(z, x, y)`）、`CopyOut`（Local→GM）。
   - 入口函数 `add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)`，
     由 `tiling` 指针反序列化 `AddCustomTilingData`。
2. **Host 侧**（`op_host/add_custom.cpp`）
   - `AddCustomTilingFunc`：读取输入 shape 求元素总数，下发 `totalLength` / `tileNum`，`SetBlockDim(1)`。
   - OpDef 声明 `x`、`y`、`z`（`DT_FLOAT16` / `FORMAT_ND`，`AutoMapping`），`OP_ADD` 注册算子。

## CPU 域调试（无需 NPU 硬件）

使用一键构建脚本（推荐）：

```bash
bash scripts/build.sh        # 等价于 bash scripts/build.sh cpu
./build/test/add_custom_test # 预期输出：PASS: add_custom z = x + y verified on [8, 2048] float16 tensor.
bash scripts/build.sh clean  # 清理 build/
```

或手动构建：

```bash
cd add_custom
mkdir -p build && cd build
cmake ..        # 如需指定 CANN 路径：cmake -DASCEND_CANN_PACKAGE_PATH=/xxx ..
make
./test/add_custom_test
```

校验逻辑：`x` 全 1.0（0x3C00）、`y` 全 2.0（0x4000），期望 `z` 全 3.0（0x4300）。

## scripts 测试数据脚本（NPU 实机用例配套）

```bash
# 1. 生成输入 x/y 与 golden 数据（默认 [8, 2048]，x=1.0、y=2.0）
python3 scripts/gen_data.py --shape 8 2048 --out data

# 也可生成随机数据：
python3 scripts/gen_data.py --shape 8 2048 --out data \
    --x-low -2.0 --x-high 2.0 --y-low -2.0 --y-high 2.0 --seed 42

# 2. 算子执行完成后，对比实际输出与 golden（支持 atol/rtol 容差）：
python3 scripts/verify_result.py --z data/z.bin --gold data/z_gold.bin \
    --shape 8 2048 --atol 1e-3 --rtol 1e-3
```

依赖：`pip install numpy`。数据文件均为 float16 little-endian 的裸二进制（.bin），
可由 ACL 端到端用例直接读写。

## NPU 实机部署

1. 使用 `msopgen` 按 `op_host` / `op_kernel` 结构生成算子包（或套用 CANN 样例工程框架）：
   ```bash
   msopgen gen -i op_def.json -f ascend910b -c custom_op add_custom
   ```
2. 编译部署算子包后，即可在 ACL / PyTorch（Ascend Extension）中调用 `add_custom`。
3. 若输入较大，可在 `AddCustomTilingFunc` 中按 `totalLength` 扩展多核切分与 `tileNum > 1` 的分片。

## 注意事项

- 当前实现假设元素总数可被 `blockDim * tileNum` 整除（NPU 路径）；CPU 调试路径单核单分片无此限制。
- 修改 `AddCustomTilingData` 字段时，必须保持 Host 与 Kernel 两侧内存布局一致。
