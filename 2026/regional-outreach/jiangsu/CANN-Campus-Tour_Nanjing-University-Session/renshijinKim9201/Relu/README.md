# Relu 算子（Ascend C）

基于 Ascend C 框架编写的 **Relu** 自定义算子工程：1 个输入、1 个输出，float16、ND 格式、4 维 shape。

---

## 一、算子功能

### 1.1 计算公式

```
y = max(x, 0)
```

逐元素线性整流：输入大于 0 时原样输出，小于 0 时输出 0，等于 0 时输出 0。

### 1.2 输入输出

| 名称 | 类型 | 数据类型 | 数据格式 | Shape | 说明 |
|---|---|---|---|---|---|
| x | 输入 | float16 | ND | 4 维 `[N4, N3, N2, N1]` | 待处理的张量 |
| y | 输出 | float16 | ND | 4 维 `[N4, N3, N2, N1]` | 与 x 同 shape、同 dtype |

- 推理规则：`InferShape` 输出与输入同 shape；`InferDataType` 输出与输入同 dtype。
- 4 维 shape 在 Host 侧按 ND 连续存储 **展平成一维**（`totalLength = N4 * N3 * N2 * N1`），
  Kernel 侧只处理一维连续区间，**不做 stride / 非连续搬运**。

---

## 二、适用环境

| 项目 | 要求 |
|---|---|
| 硬件 | Ascend 910B 系列（算子原型注册 `ascend910b`） |
| 软件 | CANN ≥ 8.0（含 `ccec` 编译器、`AscendC` 头文件、`ACL` 运行时） |
| 系统 | Linux（x86_64 / aarch64），已安装 gcc/g++ ≥ 7.3、cmake ≥ 3.16、python3、numpy |
| 环境变量 | `ASCEND_HOME_PATH`（例如 `/usr/local/Ascend/ascend-toolkit/latest`） |

环境准备：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

---

## 三、目录结构

工程根目录第一层严格只有 6 项（3 个文件夹 + 3 个文件）：

```
Relu/
├── op_host/                  # Host 侧实现（Tiling、原型、shape/dtype 推导）
│   ├── CMakeLists.txt
│   ├── relu.cpp
│   └── relu_tiling.h         # Host / Kernel 共享的 Tiling 数据结构
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── relu.cpp
├── scripts/                  # 辅助脚本、测试与验证脚本
│   ├── cmake/                # 构建配置模块
│   │   ├── config.cmake
│   │   ├── func.cmake
│   │   ├── intf.cmake
│   │   └── package.cmake
│   ├── gen_data.py           # 生成测试数据与黄金结果
│   ├── pack_run.sh           # 打自解压 .run 安装包
│   ├── run_verify.sh         # 一键验证入口
│   ├── simulate_tiling.py    # 分核/分块/搬运策略离线校验
│   ├── test_aclnn_relu.cpp   # aclnn 单算子调用测试（上板用）
│   └── verify_result.py      # 结果比对
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

---

## 四、实现设计

### 4.1 数据流

```
GM(x, 4 维 ND)
  └─ 展平 ──► 一维 [0, totalLength)
        └─ 分核 ──► 第 i 个核: [i*blockLength, min((i+1)*blockLength, totalLength))
              └─ 分块 ──► 每核切成 tileLength 大小的 tile（最后一块为尾块）
                    └─ DataCopyPad 搬入 UB ──► Relu 向量计算 ──► DataCopyPad 搬回 GM
```

### 4.2 分核：向上取整 + 余量 + 无空核

Host 侧 `TilingFunc` 分三步：

1. **定核数**：`coreNum = min(8, totalLength)`，数据少时自动缩核，保证每核至少 1 个元素；
2. **每核长度向上取整**：`blockLength = ceil(totalLength / coreNum)`；
3. **反推实际核数**：`realCoreNum = ceil(totalLength / blockLength)`，并设置 `blockDim = realCoreNum`。

第 3 步是关键：如果直接用第 1 步的 `coreNum`，向上取整会导致部分核没有数据（空核）。
例如 `totalLength = 10, coreNum = 8` 时 `blockLength = 2`，8 个核需要 16 个元素，后 3 个核无事可做；
按第 3 步反推 `realCoreNum = ceil(10 / 2) = 5`，5 个核刚好覆盖 10 个元素。

由此天然满足：

- `(realCoreNum - 1) * blockLength < totalLength` —— **没有空核**；
- 第 i 个核区间 `[i*blockLength, min((i+1)*blockLength, totalLength))` 互不重叠 —— **没有重复计算**；
- 所有核区间并集恰为 `[0, totalLength)` —— **没有遗漏**；
- 最后一个核处理 `totalLength - (realCoreNum-1)*blockLength` 个元素，即 **余量**。

Kernel 侧还会对 `coreOffset >= totalLength` 再做一次防御性判断（正常不会触发）。

### 4.3 分块：Double Buffer + UB 3/4 约束

每核内部按 `tileLength` 切块，输入队列与输出队列各 **Double Buffer**（`BUFFER_NUM = 2`），
搬运与计算可以流水并行。`tileLength` 在 Host 侧按 UB 容量推算，**保证占用不超过 UB 的 3/4**：

```
budget      = UB * 3 / 4
usable      = budget - 8KB                       # 再预留一部分，避免与框架内部占用冲突
perBuffer   = usable / (2 * BUFFER_NUM)          # 2 个队列（in/out）× 2 块缓冲
perBuffer   = perBuffer / 32 * 32                # 32B 对齐
tileLength  = perBuffer / 2                      # float16 = 2 Byte
tileLength  = min(tileLength, alignUp(blockLength, 16))
```

以 910B（UB = 192 KB）为例：

| 参数 | 数值 |
|---|---|
| `budget = 192KB * 3/4` | 147456 B |
| `usable = budget - 8KB` | 139264 B |
| `perBuffer = usable / 4` | 34816 B |
| `tileLength = 34816 / 2` | **17408 个元素** |
| 实际占用 `2*2*17408*2` | 139264 B ≤ 147456 B（3/4 UB）✔ |

> 当每核数据很少时（如 `shape = [2,3,5,7]`，`blockLength = 27`），
> `tileLength` 会被收缩到 `alignUp(27, 16) = 32`，避免"一个 tile 比整核数据还大"的浪费。

TilingData 四个字段：

| 字段 | 含义 |
|---|---|
| `totalLength` | 4 维 ND 展平后的总元素数 |
| `blockLength` | 每核元素数（向上取整，最后一核取余量） |
| `tileLength` | 单 tile 元素数（32B 对齐，由 UB 容量推算） |
| `tileNum` | 每核 tile 个数上限 = `ceil(blockLength / tileLength)` |

### 4.4 搬运：尾块必须用 DataCopyPad

Kernel 侧 **所有** GM↔UB 搬运均使用 `DataCopyPad`，而不是 `DataCopy`，原因：

1. **尾块长度不对齐**：最后一个 tile 只有 `count` 个元素，`count * 2` 字节通常不是 32B 的整数倍。
   `DataCopy` 要求搬运长度按 32B 对齐，要么补到 32B 造成越界读写，要么直接搬错长度。
2. **核间起始偏移不对齐**：`i * blockLength` 不保证是 16 的倍数（16 个 float16 = 32B），
   起始地址不对齐时 `DataCopy` 同样会报错或越界。
3. **绝对禁止**"把 `totalLength` 向上对齐后整块搬运"的写法：那样尾部会读写到张量之外的内存，
   可能踩坏相邻数据甚至触发地址非法。

`DataCopyPad` 按 **实际字节数** 搬运，本工程中：

```cpp
DataCopyExtParams copyParams(1, count * sizeof(half), 0, 0, 0);   // 只搬 count 个元素
DataCopyPad(xLocal, xGm[offset], copyParams, padParams);          // GM -> UB
DataCopyPad(yGm[offset], yLocal, copyParams);                     // UB -> GM
```

`count` 由 `min(tileLength, coreLength - offset)` 精确计算，尾块永远不会超过本核有效长度。

### 4.5 计算

```cpp
Relu(yLocal, xLocal, count);   // y = max(x, 0)，等价于 Maxs(x, 0)
```

---

## 五、编译

```bash
cd Relu

# 仅编译（Host 侧动态库 + Kernel 二进制）
bash build.sh

# 编译 + 安装目录树 + 打自解压 .run 安装包
bash build.sh package

# 清理
bash build.sh clean
```

产物：

```
build_out/
├── out/packages/vendors/customize/
│   ├── op_proto/lib/linux/x86_64/libcust_opsproto_rt2.0.so              算子原型库
│   ├── op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so   Tiling 库
│   ├── op_impl/ai_core/tbe/op_tiling/liboptiling.so                     兼容软链接
│   ├── op_impl/ai_core/tbe/kernel/ascend910b/relu/relu.o                Kernel 二进制
│   └── version.info
├── custom_opp_relu.run                                                  安装包
└── kernel/ascend910b/relu/relu.o                                        编译中间产物
```

安装：

```bash
./build_out/custom_opp_relu.run          # 解压到 ${ASCEND_OPP_PATH}/vendors/customize
```

可选参数：

| 变量 / 参数 | 说明 |
|---|---|
| `SOC_VERSION=ascend910b` | 目标 SoC，传给 `-DASCEND_COMPUTE_UNIT` |
| `-DASCEND_CANN_PACKAGE_PATH=...` | CANN 根目录，默认取 `ASCEND_HOME_PATH` |
| `-DENABLE_KERNEL_COMPILE=OFF` | 只编译 Host 侧，跳过 Kernel 编译 |
| `-DCCEC_EXECUTABLE=...` | 指定 `ccec` 路径 |

---

## 六、验证方法

### 6.1 离线验证（不需要 NPU，推荐先跑）

```bash
# 一键：分核/分块策略校验 + 生成测试数据
bash scripts/run_verify.sh 2,3,5,7

# 只校验分核/分块/搬运策略
python3 scripts/simulate_tiling.py --shape 2,3,5,7
```

`scripts/simulate_tiling.py` 用 numpy 按 Host/Kernel 完全相同的逻辑重放一遍，逐条校验：

| 校验项 | 说明 |
|---|---|
| shape 展平 | `totalLength == prod(shape)` |
| 每核长度向上取整 | `blockLength == ceil(total / coreNum)` |
| 无空核 | `(coreNum - 1) * blockLength < totalLength` |
| 区间无重叠 / 全覆盖 | 各核区间不交叠，并集恰为 `[0, totalLength)` |
| 最后一核处理余量 | 最后一个核长度 ≤ `blockLength` 且终点等于 `totalLength` |
| Double Buffer | `BUFFER_NUM == 2` |
| UB 3/4 约束 | `2 * BUFFER_NUM * tileLength * 2B <= UB * 3/4` |
| tile 搬运不越界 | 每块 `count <= tileLength`，累计搬运量等于本核长度 |
| 数值正确性 | 分块计算结果与 `numpy.maximum(x, 0)` 逐元素相等 |

典型输出：

```
[PASS] shape=[2, 3, 5, 7]       total=210      coreNum=8 blockLength=27     tileLength=32      tileNum=1
```

### 6.2 上板验证（需要 NPU）

1. 安装算子包：`./build_out/custom_opp_relu.run`
2. 编译 aclnn 测试程序：

```bash
g++ scripts/test_aclnn_relu.cpp -o build_out/test_aclnn_relu \
    -I${ASCEND_HOME_PATH}/include \
    -I${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/include \
    -L${ASCEND_HOME_PATH}/lib64 \
    -L${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib \
    -lcust_opapi -lascendcl -lnnopbase -lm
```

3. 跑算子并比对结果：

```bash
python3 scripts/gen_data.py --shape 2,3,5,7 --outdir build_out/testdata

./build_out/test_aclnn_relu build_out/testdata/input_x.bin \
                            build_out/testdata/output_y.bin 2,3,5,7

python3 scripts/verify_result.py --golden build_out/testdata/golden_y.bin \
                                 --actual build_out/testdata/output_y.bin
```

`verify_result.py` 默认 `atol = 0`（Relu 是精确运算，要求逐元素完全一致），
也可用 `--atol 1e-3` 放宽。

---

## 七、注意事项

1. **算子名与内置算子冲突**：CANN 内置了同名 `Relu` 算子（含 `aclnnRelu` 接口）。
   若安装自定义算子包后出现算子查找冲突，可将算子改名为 `ReluCustom`
   （需同步修改 `op_host/relu.cpp` 的类名与 `OP_ADD`、`op_kernel/relu.cpp` 的入口函数名）。
2. **`AscendC::Relu` 接口兼容性**：若所用 CANN 版本未提供 `Relu` 向量接口，
   把 `Relu(yLocal, xLocal, count)` 换成 `Maxs(yLocal, xLocal, static_cast<half>(0), count)`
   即可，两者语义完全一致。
3. **shell 脚本换行符**：`build.sh`、`scripts/*.sh` 必须是 LF 换行；从 Windows 拷贝时请确认，
   否则会报 `$'\r': command not found`。
4. **提交前清理**：`build_out/` 是编译产物目录，提交前请删除（`bash build.sh clean`）。

---

## 八、提交前自查

- [ ] 根目录第一层只有 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项
- [ ] 文件名大小写正确：`CMakeLists.txt`（不是 `CMakeList.txt`）、`README.md`（不是 `README.txt`）
- [ ] 没有 `test/`、`tests/` 目录（测试脚本都在 `scripts/`）
- [ ] 没有 `.git/`、`.gitignore`、`.gitattributes`、`.gitmodules`、`.gitkeep` 等 Git 文件
- [ ] 没有 `build_out/`、`__pycache__/`、`*.o`、`*.so`、`*.run`、日志、压缩包
- [ ] `bash scripts/run_verify.sh` 输出 PASS
