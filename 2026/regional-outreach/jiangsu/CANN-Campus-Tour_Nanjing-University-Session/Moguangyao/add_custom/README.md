# add_custom 自定义算子（Ascend C）

## 基本信息

| 项目 | 内容 |
|---|---|
| 活动 | 2026 江苏昇腾 CANN 高校开发者训练营 · 河海大学专场 |
| 学校 | 河海大学 |
| 姓名 | 莫光耀（Moguangyao） |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 功能 | `z = x + y`，逐元素加法 |
| 输入 | `x`、`y`：float16，2 维 `[N2, N1]`，ND |
| 输出 | `z`：float16，形状同输入，ND |
| 目标芯片 | Ascend 910B（`ascend910b`） |
| 验证环境 | CANN 9.2.0 / Ubuntu 24.04（WSL2） / CPU 调试模式 |

## 文件结构

```
add_custom/
├── op_host/add_custom.cpp          # 算子原型（x, y -> z）+ InferShape + TilingFunc
├── op_host/CMakeLists.txt
├── op_kernel/add_custom.cpp        # 多核切分 + 分块循环 + 尾块 + 双缓冲
├── op_kernel/add_custom_tiling.h   # host/kernel 共享 tiling 结构体
├── op_kernel/CMakeLists.txt
├── CMakeLists.txt
├── CMakePresets.json
├── build.sh
└── README.md
```

## 实现要点

1. **Tiling**：host 把输入各维相乘得到 `size`，`SetBlockDim(8)`。
2. **多核切分**：910B 每 AI Core 含 2 个 AIV，实际 `coreNum = blockDim × 2 = 16`；
   `perCore = total / coreNum`，末核吸收余数，保证区间连续、无重叠、无遗漏。
3. **分块与尾块**：每块 `TILE_LEN = 1024` 个 half，最后一块按剩余长度搬运。
4. **双缓冲**：`BUFFER_NUM = 2`，搬运与计算流水重叠。

## 编译与打包

```bash
source /usr/local/Ascend/cann/set_env.sh
cd add_custom          # 进入本算子目录
bash build.sh
# 产物: build_out/custom_opp_ubuntu_x86_64.run
```

## 验证情况

开发阶段已通过 CPU 调试（tikicpulib）验证：2 维 `[64, 32]` 共 2048 个元素，
`z = x + y` 逐元素结果全部正确：

```
抽查: c[0]=0.000000 c[1]=0.750000 c[2047]=2.250000
PASS: 2048 个元素 z = x + y (float16) 全部正确
```

按提交要求，CPU 调试用例与算子原型 JSON 已移除；`bash build.sh` 可正常打包。

## 说明与限制

- 仅支持 float16；输入为 2 维 `[N2, N1]`，kernel 内按连续内存展平处理。
- CPU 调试下 `DataCopy` 长度需 32B 对齐（half 即 16 元素倍数）。
- 本机无 NPU，未做真机验证；已完成 CPU 调试与算子包编译验证。
- CANN 构建系统不支持含空格的路径。
