# add_custom 算子（Ascend C）

逐元素加法算子：对两个输入张量 `x`、`y` 做逐元素相加，输出 `z`。

```
z = x + y
```

## 1. 算子规格

| 项目 | 取值 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`，shape 相同 |
| 输出 | `z`，shape 与输入相同 |
| Shape | 2 维 `[N2, N1]` |
| 数据类型 | `float16`（half） |
| 数据格式 | `ND` |
| 算子类型 | Vector（逐元素）算子 |

ND 格式下 `[N2, N1]` 在内存中按行优先连续排布，因此 Kernel 侧可以把它当成一个长度为
`totalLength = N2 * N1` 的一维数组来处理；`N2`、`N1` 同时写进 Tiling 结构体，用于
Host 侧校验与日志（见 `op_kernel/add_custom_tiling.h`）。

## 2. 目录结构

```
add_custom/
├── op_host/                       Host 直调层
│   ├── add_custom.asc              ACL 初始化 + Tiling 计算 + <<<>>> 拉起 kernel + main
│   └── data_utils.h               .bin 文件读写工具
├── op_kernel/                     NPU 计算层
│   ├── add_custom_tiling.h        Tiling 常量 + 结构体（kernel 与 host 共用）
│   └── add_custom_kernel.asc      Kernel 实现（KernelAdd 类 + 核函数入口）
├── scripts/                       测试脚本
│   ├── gen_data.py                生成 float16 输入数据
│   ├── golden.py                  Golden 计算
│   └── verify_result.py           精度验证
├── build.sh                       构建脚本（可选一键跑通）
├── CMakeLists.txt                 CMake 构建配置
└── README.md                      本文件
```

## 3. 环境要求

- CANN Toolkit（含 ASC 编译器驱动），已 `source set_env.sh`
- 一张 Ascend NPU（默认按 `Atlas A2 系列 / dav-2201` 编译；其它型号见 4.3）
- Python 3 + numpy（生成测试数据、精度验证）

## 4. 构建与运行

### 4.1 编译

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整
cd add_custom
bash build.sh                                        # 产物：build/add_custom
```

### 4.2 运行 + 精度验证

`build.sh --run` 会把"生成数据 → 跑 kernel → 精度验证"一次做完：

```bash
bash build.sh --run 512 4096      # 参数是 shape [N2, N1]，不传默认 512 4096
```

等价的单步命令：

```bash
mkdir -p build && cd build
cmake .. && make -j$(nproc)

python3 ../scripts/gen_data.py 512 4096    # 生成 input/*.bin 与 output/golden.bin
mkdir -p output
./add_custom 512 4096                      # 参数是 N2、N1
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

运行前会删掉旧的 `output/output.bin`，避免把上一次的结果误当成这一次的输出。

### 4.3 换芯片 / 换 shape

```bash
bash build.sh --clean                    # 清掉 build/ 重新编译
NPU_ARCH=dav-3510 bash build.sh          # 编 A5(Atlas 3510) 版本
bash build.sh --run 256 8192             # 换一组 shape 跑
```

`gen_data.py` 与 `add_custom` 必须用同一组 `N2/N1`，否则 Host 侧会报
`file size xxx != expected size yyy`。

## 5. 设计说明

### 5.1 多核切分（Tiling）

Host 侧先按 `TILE_LENGTH = 8192`（16 KB / float16）把数据切成 tile，再把 tile 均分给各核：

```
totalTiles      = ceil(totalLength / TILE_LENGTH)
coreNum         = min(设备可用 Vector Core 数, totalTiles)
tilesPerCore    = ceil(totalTiles / coreNum)
blockNum        = ceil(totalTiles / tilesPerCore)
numPerCore      = tilesPerCore * TILE_LENGTH
tailNumLastCore = totalLength - numPerCore * (blockNum - 1)
```

- 前 `blockNum - 1` 个核各处理 `numPerCore` 个元素；
- 最后一个核处理 `tailNumLastCore` 个元素，把除不尽的尾巴收掉；
- 数据量很小（`totalTiles < 核数`）时不强行占满所有核，避免空跑。

举例：`[512, 4096]` → `totalLength = 2,097,152`，`totalTiles = 256`，40 核设备上
`tilesPerCore = 7`、`blockNum = 37`、`numPerCore = 57,344`，最后一核处理
`2,097,152 - 57,344 * 36 = 33,536` 个元素。

### 5.2 UB 分配与双缓冲

| Buffer | 大小 | 说明 |
| --- | --- | --- |
| `inQueueX` | 16 KB × 2 | 输入 x |
| `inQueueY` | 16 KB × 2 | 输入 y |
| `outQueueZ` | 16 KB × 2 | 输出 z |
| 合计 | 96 KB | 910B 单核 UB 为 192 KB，余量充足 |

`DOUBLE_BUFFER = 2` 让第 i 块的搬运（MTE2 / MTE3）与第 i-1 块的计算（Vector）重叠，
形成 `CopyIn → Compute → CopyOut` 三级流水。

### 5.3 对齐与尾块处理

DMA 搬运要求 32 Byte（float16 即 16 个元素）对齐：

- 整块（`count` 个元素对应的字节数是 32 的整数倍）走 `DataCopy`，一次大包搬完，带宽最高；
- 不满一块的尾块走 `DataCopyPad`，由硬件补齐非对齐边界，避免越界读写或漏搬。

这条分支在 `CopyGmToUb` / `CopyUbToGm` 中按 `(count * sizeof(half)) % ALIGN_BYTES` 判断。

### 5.4 精度口径

float16 只有约 3~4 位有效十进制数字，验证脚本按常用"双千分之一"口径：

```
|output - golden| <= ATOL + RTOL * |golden|,  ATOL = RTOL = 1e-3
```

Golden 用 float32 计算后再舍入回 float16（见 `scripts/golden.py`），等价于硬件"内部高精度
计算 + 结果舍入一次"的语义，这样差值里只剩最后一次舍入的误差。

## 6. 关键流程走读

1. **Host**（`op_host/add_custom.asc`）
   `aclInit` → `aclrtSetDevice` → 查 `ACL_DEV_ATTR_VECTOR_CORE_NUM` → 算 Tiling →
   申请 device 内存并把输入 `.bin` 拷进去 → `add_custom_kernel<<<blockNum, nullptr, stream>>>(...)`
   → `aclrtSynchronizeStream` → 结果拷回 Host 写 `output/output.bin`。
2. **Kernel**（`op_kernel/add_custom_kernel.asc`）
   `Init` 解析 Tiling 并把自己那段 GM 挂到 `GlobalTensor` → `Process` 按 tile 循环：
   - `CopyIn`：`x`、`y` 各搬一块到 UB，`EnQue` 入队；
   - `Compute`：`Add(zLocal, xLocal, yLocal, count)` 做逐元素加法，`EnQue` 到输出队列；
   - `CopyOut`：结果搬回 GM，`FreeTensor` 归还 buffer。

## 7. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `ASCEND_HOME_PATH 未设置` | 没 `source set_env.sh` |
| `find_package(ASC REQUIRED)` 失败 | CANN 版本过低或环境没配好，确认 `ASCEND_HOME_PATH` 下存在 ASC 编译器驱动 |
| `file size xxx != expected size yyy` | 生成数据时的 shape 与运行时参数不一致，两处要用同一组 `N2/N1` |
| 精度验证失败且误差很大 | 检查是否用了上一次残留的 `output/output.bin`；`build.sh --run` 已自动删除 |
| 设备架构不匹配（如 910B 上编 A5 版本） | `NPU_ARCH=dav-2201 bash build.sh --clean` |
