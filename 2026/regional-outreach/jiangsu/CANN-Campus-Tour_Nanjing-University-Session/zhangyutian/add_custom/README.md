# add_custom 算子

Ascend C 自定义算子：**逐元素加法** `z = x + y`。

## 算子规格

| 项目 | 取值 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，输出 `z` |
| 数学公式 | `z = x + y` |
| 张量维度 | 2 维，`[N2, N1]` |
| 数据类型 | `float16`（`half`） |
| 数据格式 | `ND` |
| 框架 | Ascend C（CANN） |

`x`、`y`、`z` 形状、dtype、format 完全一致。

## 目录结构

```
add_custom/
├── CMakeLists.txt               # 根构建脚本
├── scripts/
│   └── build.sh                 # 一键编译脚本
├── config/
│   └── local_cmake.cmake        # CANN 路径等本地配置（需修改）
├── op_graph/
│   └── add_custom.json          # 算子定义（op def）
├── op_host/
│   ├── CMakeLists.txt           # host tiling 库构建
│   └── add_custom.cpp           # host 侧 Tiling + 算子注册
├── op_kernel/
│   ├── CMakeLists.txt           # 设备核独立编译（验证用）
│   ├── add_custom.cpp           # 设备核（Ascend C）
│   └── add_custom_tiling.h      # host/device 共享 Tiling 结构
└── test/
    ├── CMakeLists.txt           # 注册 NPU 功能测试
    └── add_custom_test.py       # NPU 功能测试
```

## 实现要点

### Host 侧（`op_host/add_custom.cpp`）
- 从 `TilingContext` 读取 `x`、`y` 的 2D 形状，校验维度与形状一致。
- 将张量展平为一维元素序列，按 `blockSize = 8192` 元素分块，计算
  `blockCount` 与最后一块 `lastBlockSize`。
- 将分块参数写入共享的 `AddCustomTilingData`，经 `GetTilingData` 下发设备。
- 通过 `OpDefRegistry<AddCustomTiling>("add_custom")` 完成算子注册。

### 设备核（`op_kernel/add_custom.cpp`）
采用 **Ascend C 新 API（`TPipe` / `TQue`）** 实现：
1. 读取 Tiling 数据，得到分块参数。
2. 为 `x`、`y`、`z` 各建一个 UB 队列（`TQue`）。
3. 按块循环：
   - `DataCopy` 将 `x`/`y` 本块从 GM 搬到 UB；
   - `Add` 在向量单元完成逐元素加法；
   - `DataCopy` 将结果 `z` 从 UB 搬回 GM。
4. 最后一块按 `lastBlockSize` 处理不满块，保证越界安全。

> 单缓冲即可保证正确性；`blockSize` 与缓冲数量是主要性能调优点（见下方扩展）。

### 共享 Tiling 结构（`op_kernel/add_custom_tiling.h`）
`AddCustomTilingData` 为纯 POD（仅 `int32_t` 成员），host 与 device 两侧内存布局严格一致，
无填充差异风险。

## 构建

### 一键构建（推荐）

```bash
./scripts/build.sh            # 定位 CANN → 加载环境 → 配置 → 编译
./scripts/build.sh --clean    # 删除 build 目录后全新构建
./scripts/build.sh --test     # 构建完成后运行 ctest
./scripts/build.sh -j 16      # 指定编译并行度（默认 CPU 核数）
```

CANN 路径按「环境变量 `ASCEND_INSTALL_PATH` → 常见默认安装路径」的优先级自动解析；
均未找到时会提示设置环境变量。

### 手动构建

1. 修改 `config/local_cmake.cmake`，填入本机 CANN 安装路径
   （若通过 `-DASCEND_INSTALL_PATH=...` 传入，则以命令行/环境变量为准，该文件不覆盖）：
   ```cmake
   set(ASCEND_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit/latest")
   ```
2. 配置并构建：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash   # 按实际路径
   cmake -S . -B build
   cmake --build build
   ```
   - `build/host_lib/libadd_custom_tiling.so`：host tiling 库。
   - 设备核由 **ATC / 算子开发工具链** 依据 `op_graph/add_custom.json`
     中 `kernel.msnp.select.src_path` 自动调用 AscendC 编译器（`ccec`）编译。
     `op_kernel/CMakeLists.txt` 仅用于独立编译验证；若环境未配置 AscendC 编译器，
     该目标编译失败属预期，不影响生产构建。

3. 按 CANN 算子开发流程打包算子包，并设置 `ASCEND_CUSTOM_OPPATH` 指向该包。

## 测试

```bash
# 构建后
ctest --test-dir build
# 或直接运行
python test/add_custom_test.py
```
- 测试在 `npu:0` 上构造 `[4096, 4096]` 的 `float16` ND 张量，调用算子，
  与 CPU `float32` 参考比对，容忍 `1e-2`。
- 无设备 / 无 `torch_npu` 时脚本自动 SKIP（退出码 0）。
- Python 入口默认为 `torch_npu.npu_add_custom`；若你的算子包注册方式不同
  （如 `torch.ops.add_custom.add_custom`），修改测试内 `call_add_custom` 即可。

## 芯片与版本说明

- `op_graph/add_custom.json` 的 `kernel.msnp.select.chip` 列出常见 Ascend 芯片
  （910B 系列、310P 系列）。请按你的目标芯片调整该列表。
- 设备核使用 Ascend C **新 API**（`TPipe` / `TQue` / `LocalTensor`），
  需 CANN 8.0 RC3 及以上版本。若使用更早版本，请改写为传统
  `DataCopy` + `SetFlag`/`WaitFlag` + `LocalMem` 形式。
- `api_version` 为 `1.1.0`，如与你的 CANN 算子定义 schema 不一致，按工具链要求调整。

## 可扩展方向

- **双缓冲 / 流水线**：将 `TQue` 块数设为 2，重叠 DMA 与向量计算以提升吞吐。
- **多核并行**：结合 `GetBlockNum()` / `GetBlockNumInDie()` 做核间数据切分。
- **更大 `blockSize`**：受 UB 容量限制（910B 单核约 192~248KB），
  单缓冲 8192 元素 ≈ 16KB/队列，余量充足，可适度放大。
- **dtype / 维度泛化**：当前限定 `half` 与 2D；如需支持 `float32` 或 N-D，
  需同步修改 op def 的 `data_type`、`shape` 及 host tiling 的维度处理。
