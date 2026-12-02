# add_custom 自定义算子（AscendC）

对两个 2 维 float16 张量执行逐元素加法：`z = x + y`。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 逐元素加法 `z = x + y` |
| 输入 x | float16，2 维 `[N2, N1]`，ND |
| 输入 y | float16，2 维 `[N2, N1]`，ND（与 x 同形状） |
| 输出 z | float16，2 维 `[N2, N1]`，ND（与输入同形状） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 计算语义 | IEEE 754 float16 加法（舍入到最近偶数）；溢出 -> ±inf；支持次正规数 |

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom_tiling.h      # Tiling 数据结构（op_host 与 op_kernel 共用）
│   ├── add_custom_tiling.cpp    # tiling 实现：校验 2 维/float16/ND/同形状，生成 totalSize
│   └── op_proto.json            # 算子信息（名称/输入输出/类型/格式/形状/内核与 tiling 路径）
├── op_kernel/
│   └── add_custom.cpp           # AscendC 内核：4KB 分块 DataLoad -> 向量 Add -> DataStore
├── scripts/
│   └── build.sh                 # 一键构建
├── CMakeLists.txt
└── README.md
```

## 构建（需要 CANN 环境：Linux + Ascend NPU）

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按本机安装路径调整
bash scripts/build.sh
```

产物（位于 `build/`）：

- `libkernel.so`：AscendC 内核
- `libtiling.so`：tiling 库
- `op_proto.json`：算子信息（按 CANN 自定义算子约定放置）

## 实现说明

- **内核**（`op_kernel/add_custom.cpp`）：按 2048 个 float16（4KB）分块处理：
  MTE2 `DataLoad` -> 向量指令 `Add` -> MTE3 `DataStore`；
  尾块长度不足 16 字节时用 `DataLoadPad` 零填充加载，仅写回有效长度，避免越界读。
- **Tiling**（`op_host/add_custom_tiling.cpp`）：校验 2 维 / float16 / ND / 三张量同形状，
  生成元素总数供内核分块。
- 规格未要求 Broadcast：x、y 同形状的约束在 tiling 中校验；如需支持 Broadcast，
  可在 tiling 与内核中扩展形状映射逻辑。

## 注意

- `op_host/op_proto.json` 按 CANN 8.x 自定义算子模板书写；若与本地 CANN 版本模板字段
  存在出入，请以本地模板为准微调。
- 内核与 tiling 代码按 CANN 8.0 的 AscendC / tiling API 约定编写；若本地 CANN 版本的
  API 签名不同，请做相应微调。
