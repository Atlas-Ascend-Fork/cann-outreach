# add_custom 算子

## 1. 功能说明

`add_custom` 是一个基于 Ascend C 编程语言实现的逐元素加法算子。

- 数学公式：`z = x + y`
- 输入：`x`、`y`，两个形状相同的二维张量
- 输出：`z`，与输入同形状
- Shape：2 维，如 `[N2, N1]`
- 数据类型：`float16`
- 数据格式：`ND`

例如输入形状为 `[64, 128]`，则输出也同为 `[64, 128]`，逐元素满足 `z[i][j] = x[i][j] + y[i][j]`。

## 2. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：tiling 计算、shape 推导、算子注册
│   └── add_custom_tiling.h     # tiling 数据结构（Host / Kernel 共用）
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：CopyIn -> Compute(Add) -> CopyOut
├── scripts/
│   ├── gen_data.py             # 生成测试输入与 golden 结果
│   └── verify.py               # 输出结果与 golden 结果精度比对
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文档
```

## 3. 实现要点

1. **多核切分**：Host 侧按总元素数计算 `coreNum`（最多 8 核），每核负责 `blockLength` 个元素，且按 32B（float16 下 16 个元素）对齐，方便 DMA 搬运。
2. **块内切分**：单核内部按 `tileLength = 1024` 个元素切块，尾块长度单独记录为 `lastTileLength`。
3. **双缓冲流水**：Kernel 侧开启 `BUFFER_NUM = 2`，搬运与计算可以让不同 tile 重叠执行。
4. **尾核保护**：`offset >= totalLength` 的核直接返回，最后一核按真实剩余元素数裁剪，避免越界。
5. **数据类型**：全程 `half`（float16），`AscendC::Add` 直接完成向量化逐元素加法，无标量循环。

## 4. 编译方法

前置条件：

- 已安装 CANN Toolkit，并且 `ASCEND_HOME_PATH` 指向 `ascend-toolkit/latest`
- 已安装 cmake（>= 3.16）、g++（Ascend 环境默认自带）

```bash
# 进入工程根目录
cd add_custom

# 给脚本加可执行权限（首次）
chmod +x build.sh

# 编译，默认 SOC_VERSION=ascend910b1
./build.sh

# 或指定芯片型号
./build.sh ascend310p3
```

产物位置：`build_out/`（算子库文件），`build/` 为中间产物目录。

## 5. 验证方法

### 5.1 准备数据

```bash
cd add_custom
python3 scripts/gen_data.py --shape 64 128 --out ./data
```

会生成：

- `data/input_x.bin`
- `data/input_y.bin`
- `data/golden_z.bin`（numpy 计算的 `x + y`，作为参考结果）

### 5.2 执行算子

把 `data/input_x.bin`、`data/input_y.bin` 作为算子输入 `x`、`y`，输出写入 `data/output_z.bin`（按实际执行框架的调用方式执行，例如通过 Ascend 算子测试框架 aclnn 调用）。

### 5.3 比对结果

```bash
python3 scripts/verify.py --output ./data/output_z.bin --golden ./data/golden_z.bin
```

判定标准：`|out - golden| <= atol + rtol * |golden|`，默认 `atol = rtol = 1e-2`（float16 精度下合理）。

输出 `[PASS]` 表示结果正确，输出 `[FAIL]` 会列出不满足精度的位置索引。

## 6. 说明

- 本工程按照题目要求仅生成完整工程文件，交付时不需要编译、运行或执行测试。
- 根目录严格只包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项，不含 `.git/`、`.gitignore` 等 Git 元数据，也不含缓存、日志、编译产物。
- `build.sh` 运行后会生成 `build/`、`build_out/` 目录，提交前请删除，保持模板结构干净。
