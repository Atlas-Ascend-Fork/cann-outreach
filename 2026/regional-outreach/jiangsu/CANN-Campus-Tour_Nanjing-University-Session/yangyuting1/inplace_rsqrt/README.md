# InplaceRsqrt 原位算子 (AscendC) —— 升级版

功能：原位计算 `self = 1 / sqrt(self)`，结果覆盖输入张量。

## 规格说明

| 项目 | 说明 |
|------|------|
| 数据类型 | float16 (half) |
| 格式 | ND，4 维 shape `[N4, N3, N2, N1]`，支持动态 shape |
| 输入 | `self`（GM 侧原位覆盖） |
| 输出 | 无独立输出，覆盖 self |
| 向量指令 | `vrsqrt`（通过 `AscendC::Rsqrt` 高层接口下发） |

## 目录结构

```
inplace_rsqrt/
├── op_kernel/inplace_rsqrt_kernel.cpp   # 设备侧 kernel（两级 tiling + DataCopyPad + ping-pong）
├── op_host/inplace_rsqrt.cpp            # host 侧：动态 shape / 两级 tiling / 注册
├── op_host/inplace_rsqrt_tiling.h       # tiling 数据结构（6 字段）
├── test/inplace_rsqrt_test.cpp          # ACL 单算子调用与结果校验
├── check_syntax.py                      # 结构快检脚本
├── CMakeLists.txt
├── build.sh                             # 编译脚本
└── README.md
```

## 升级要点（相对基础版）

1. **两级 tiling**：host 一次算完核间切分（`perCoreNum`/`perCoreRemain`）与 UB 分块
   （`tileNum`/`alignCount`），kernel 只消费元数据，避免各核重复计算切分策略。
2. **对齐搬运**：主块走整块 `DataCopy`；尾块非 32B 对齐时走 `DataCopyPad`
   （按 `__CCE_AICORE__` 条件编译，旧 SoC 回退对齐搬运）。
3. **平台核数查表**：`PlatformInfoManager::GetCoreNumAiv()` 动态获取向量核数，不再硬编码。
4. **动态 shape**：维度为 -1 时编译期按 1 兜底，运行期以 kernel 实际 `totalNum` 驱动。
5. **完整校验**：维度数、数值溢出（> 4G 元素）、零元素均校验。
6. **ACL 单算子示例**：`test/inplace_rsqrt_test.cpp` 演示离线 kernel 的
   加载、launch、结果校验（含 IEEE754 half↔float 转换）。

## 编译命令

```bash
bash build.sh                  # 默认 Ascend910B，产出 kernel + host 库
bash build.sh -t               # 同时编译 ACL 测试程序（需昇腾环境）
bash build.sh -v Ascend310B    # 指定 SoC 版本
CANN_PATH=/path/to/latest bash build.sh
```

产物：
- `build/inplace_rsqrt.o` —— kernel 侧目标文件
- `build/libinplace_rsqrt.so` —— host 侧算子库
- `build/inplace_rsqrt_test` —— ACL 校验程序（-t 时）

## 运行校验（昇腾环境）

```bash
cd build && ./inplace_rsqrt_test
# 输出 RESULT: PASS 即全部元素 1/sqrt(x) 误差 < 1e-2
```
