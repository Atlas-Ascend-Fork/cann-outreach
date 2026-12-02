# add_custom

Ascend C 实现的逐元素加法算子：`z = x + y`。

## 算子定义

| 项 | 值 |
|---|---|
| 算子名称 | add_custom |
| 计算 | z = x + y（逐元素） |
| 输入 | x, y：2 维张量 `[N2, N1]`，float16 |
| 输出 | z：`[N2, N1]`，float16 |
| 数据格式 | ND（行主序连续） |
| 编程模型 | Ascend C SIMD（`asc_add`），单文件 `.asc`（Host + Device 同文件） |

## 文件说明

```
add_custom/
├── add_custom.asc   # 算子实现 + Host 侧调用/精度校验（单文件）
└── CMakeLists.txt   # find_package(ASC) 构建配置
```

## 编译与运行

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd add_custom

# ① NPU 域（需 Atlas A2/A3 真机执行）
cmake -S . -B build -DCMAKE_ASC_ARCHITECTURES=dav-2201
cmake --build build -j
./build/add_custom 64 2048          # 参数：N2 N1

# ② CPU 域孪生调试（无 NPU 时验证精度，仅 SIMD 支持）
cmake -S . -B build_cpu -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201
cmake --build build_cpu -j
./build_cpu/add_custom 64 2048
```

参数说明：`./add_custom [N2] [N1]`，默认 `64 2048`；要求 `N1 % 16 == 0`（fp16 下每行 32B 对齐），否则直接报错退出。

## 实现要点

- **按行切核**：`rowsPerBlock = ceil(N2 / block_num)`，每个核处理行区间 `[r0, r1)`，用内置变量 `block_num` 适配实际核数。
- **核内分块**：单核数据超过一个 tile（4096 元素 / 8 KB）时循环多趟搬运，尾块用 `min` 收敛，支持任意长度。
- **对齐约束前置**：`asc_copy_*` 按字节搬运需 32B 对齐，Host 侧校验 `N1 % 16` 并给出明确报错。
- **fp16 精度判定**：数据取值限定在 fp16 精确可表示范围内，同时保留 `1e-3` 相对容差，避免 fp32 golden 与 fp16 舍入之间的半 ULP 误判。

## 实测结果（CPU 域孪生调试）

| shape | 说明 | 结果 |
|---|---|---|
| `[64, 2048]` | 131072 元素 | max diff = 0，逐位相等 |
| `[64, 2064]` | 含尾块（每核 4 tile + 128 元素） | max diff = 0 |
| `[3, 4096]` | 行数 < 核数，多余核提前 return | max diff = 0 |
| `[64, 2008]` | N1 非 16 倍数 | 被对齐校验拦截，exit 2 |
