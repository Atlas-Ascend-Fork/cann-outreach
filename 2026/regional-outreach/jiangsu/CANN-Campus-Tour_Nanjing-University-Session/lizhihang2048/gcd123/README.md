# Gcd123 —— Ascend C 自定义算子（求最大公约数）

基于 CANN 工程化算子开发方式（Ascend C 框架）实现的 GCD 算子。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123`（算子类型 `Gcd123`） |
| 功能 | 逐元素求最大公约数 |
| 输入 | `self`、`other`（2 个必选输入） |
| 输出 | `out`（1 个必选输出） |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 的 Shape 必须满足 Broadcast 关系；`out` 的 Shape 为二者广播后的 Shape |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 计算框架 | Ascend C（AI Core / AIV 核） |

### 计算语义

GCD 本质是整数运算，本算子对 float16 输入的约定如下：

1. `self`、`other` 逐元素按**向零截断**转为 `int32`（越界 / NaN / Inf 一律按 0 处理）；
2. 取绝对值后用欧几里得辗转相除法求 `GCD(|a|, |b|)`，约定 `gcd(0, 0) = 0`；
3. 结果转回 `float16` 写入 `out`（结果超过 float16 表示范围时饱和为 inf）。

示例：`self=12.0, other=18.0 → out=6.0`；`self=-12.0, other=18.0 → out=6.0`；`self=0.0, other=5.0 → out=5.0`。

## 目录结构

```
gcd123/
├── op_host/
│   ├── gcd123.cpp          # 算子原型注册（OpDef + OP_ADD）、广播 InferShape、
│   │                       #   InferDataType、TilingFunc
│   └── CMakeLists.txt      # 原型库 / Tiling 库 / 单算子 API 库构建
├── op_kernel/
│   ├── gcd123.cpp          # Ascend C Kernel 实现（GM -> UB -> 标量 GCD -> GM）
│   ├── gcd123_tiling.h     # TilingData 结构定义（Host / Kernel 共用）
│   ├── CMakeLists.txt      # Kernel 构建配置
│   └── testcases/
│       ├── main.cpp        # aclnn 单算子 API 测试程序（含 Host 参考实现对比）
│       └── CMakeLists.txt  # 测试程序编译配置
├── scripts/
│   ├── deploy.sh           # 算子包部署脚本
│   └── gcd123.json         # msopgen 算子原型定义（重新生成工程骨架时使用）
├── build.sh                # 编译入口脚本
├── CMakeLists.txt          # 工程构建配置
└── README.md
```

## 编译与部署

> 环境要求：Linux + 昇腾 AI 处理器 + CANN（建议 8.5+ / 9.x）。
> 芯片型号默认 `ascend910b`，可通过环境变量 `ASCEND_COMPUTE_UNIT` 或
> `cmake -DASCEND_COMPUTE_UNIT=<soc_version>` 覆盖，并与 `op_host/gcd123.cpp`
> 中 `AddConfig(...)` 保持一致。

### 1. 编译

```bash
source /usr/local/Ascend/cann/set_env.sh

cd gcd123
./build.sh                 # 可选：-t Debug -j 8
```

成功后 `build_out/` 下生成 `.run` 算子安装包及 `op_api/include/aclnn_gcd123.h`、
`op_api/lib/libcust_opapi.so`。

### 2. 部署

```bash
./scripts/deploy.sh        # 默认安装到 .../opp/vendors/customize
# 或指定路径：./scripts/deploy.sh /your/install/path
```

### 3. 编译并运行测试

先部署算子包，再编译测试程序（位于 `op_kernel/testcases/`）：

```bash
cd op_kernel/testcases
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE \
          -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make
cd ..
./output/gcd123_test
```

期望输出 `PASS: 120 个元素全部与 Host 参考实现一致`，返回码 0。

## Tiling 与多核策略

- **多核切分**：输出总元素数 `totalLength` 按启动核数均分，余数分配给前几个核，
  避免任何元素遗漏或重复；启动核数不超过数据量（小数据不启动空核）。
- **核内分块**：每核数据按 `tileLength = 2048` 个元素（4KB fp16）分 tile 循环，
  GM -> UB 经 `DataCopy`（MTE 流水），标量完成 GCD 后写回 GM；
  三个 queue 均为双缓冲（`BUFFER_NUM = 2`），单核 UB 占用约 24KB，远小于 256KB 上限。
- **越界保护**：每个 tile 只搬运/写回其有效元素数，最后一块不会越界读写 GM。
- **广播处理**：广播关系在 Host 侧 `InferShape` 推导（右侧对齐、逐维相等或为 1、
  支持 `-1` 动态维度解析）；Kernel 侧对输出元素线性计算，无需感知广播结构。

## 说明与限制

1. **核数配置**：`op_host/gcd123.cpp` 中 `MAX_BLOCKS = 8` 为各系列芯片均支持的保守值；
   在 AIV 核数更多的芯片（如 Atlas A2 训练系列，48 核）上可上调以提升吞吐。
2. **动态 shape**：`TilingFunc` 依赖输出 shape 在 tiling 时可确定；纯动态 shape 场景
   需要配合 CANN 的运行时 tiling 机制另行适配。
3. **性能**：GCD 的辗转相除是串行的标量运算，本实现优先保证正确性与工程完整性；
   若需更高性能，可后续用向量 API 做 float16->int32 转换（`Cast`，32 字节对齐）并
   将欧几里得迭代向量化（以固定迭代次数的掩码比较实现）。
4. **构建配置**：CMake 依赖 CANN 包提供的 `npu_op_code_gen` / `npu_op_library` /
   `npu_op_kernel_*` 函数；若所用 CANN 版本模板有差异，可用 `scripts/gcd123.json`
   重新生成骨架：`msopgen gen -i scripts/gcd123.json -c ai_core-<soc_version> -lan cpp -out Gcd123`，
   再将本工程的 `op_host/gcd123.cpp`、`op_kernel/gcd123.cpp`、`op_kernel/gcd123_tiling.h`
   放入生成工程对应目录。
5. **测试程序**：`op_kernel/testcases/main.cpp` 按标准 aclnn 两段式调用（推理 workspace ->
   执行）编写，若生成的 `aclnn_gcd123.h` 签名有细微差异，以生成文件为准做同步调整。
6. 编译、部署、运行均需在 Linux + CANN 环境完成；本仓库为纯源码交付。
