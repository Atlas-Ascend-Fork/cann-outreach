# InplaceRsqrt 算子（Ascend C，原位 1/√x）

## 1. 算子功能

对输入张量 **self** 原位计算倒数平方根，结果直接写回 `self` 的显存地址，不产生第二个输出张量：

```
self ← 1 / sqrt(self)
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | InplaceRsqrt |
| 输入 / 输出 | 1 个张量 `self`；输出与输入**同址**（in-place 覆盖） |
| Shape | 4 维，如 `[N4, N3, N2, N1]`（ND 格式，按元素总数一维化计算） |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 计算方式 | 向量化：`Rsqrt`（底层对应 vrsqrt 向量指令），整块处理，无标量逐元素循环 |
| 内存收益 | 原位只需 1 份 UB 缓冲，UB 利用率是“输入+输出分离”版本的 2 倍 |

语义说明：

- `self` 必须可写；执行后原值被覆盖，调用方不能再依赖旧值；
- 元素总数按 32B（16 个 half）对齐时走 `DataCopy` 快路径，尾块用 `DataCopyPad`；
- 非原位场景可把 `self` 拷一份再调用，本算子不负责保护输入。

## 2. 适用环境

- CANN：8.0.RC1 及以上（Ascend C 算子工程）
- 硬件：Atlas A2 / A3（Ascend 910B、910B3 等），使用 AIV 核
- 系统：Ubuntu 22.04 / openEuler 22.03，gcc 11.3，CMake ≥ 3.16
- 使用前：`source ${ASCEND_HOME_PATH}/set_env.sh`

## 3. 目录结构

```
InplaceRsqrt/
├── CMakeLists.txt                      构建配置
├── build.sh                            构建入口
├── README.md                           本文件
├── op_host/
│   ├── inplace_rsqrt_def.cpp           算子原型定义（OpDef，1 个张量 self）
│   ├── inplace_rsqrt_infershape.cpp    InferShape / InferDataType（原位：与输入一致）
│   ├── inplace_rsqrt_tiling.cpp        Tiling 计算与注册
│   └── inplace_rsqrt_tiling.h          TilingData / CompileInfo 定义
├── op_kernel/
│   ├── inplace_rsqrt.cpp               kernel 入口（按 tiling key 分发）
│   ├── inplace_rsqrt.h                 kernel 实现（TQue 流水 + Rsqrt + 原位写回）
│   ├── inplace_rsqrt_tiling_data.h     kernel 侧 TilingData
│   └── inplace_rsqrt_tiling_key.h      tiling key（schMode，仅 float16 一种）
└── scripts/
    ├── check_project.py                提交前结构/合规自检
    ├── gen_data.py                     生成 half 输入与 1/√x 参考结果
    └── run_verify.sh                   一键自检
```

## 4. 编译命令

```bash
cd InplaceRsqrt
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际安装路径
source ${ASCEND_HOME_PATH}/set_env.sh
bash build.sh
# 产物：build/libinplace_rsqrt.so
```

## 5. 验证方法

### 5.1 提交前结构自检（无需 NPU，必做）

```bash
bash scripts/run_verify.sh
```

自检内容：

1. 根目录**恰好六项**：`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`；
2. 无 `.git/`、`.gitignore`、`test/`、`build/`、日志、压缩包等禁止项；
3. `op_kernel` 中存在向量化指令（`Rsqrt`），`op_host` 中存在 InferShape 与 Tiling 注册；
4. 打印逐项文件清单，可直接粘贴进作业说明。

### 5.2 数值验证（有 NPU 时）

```bash
python3 scripts/gen_data.py --shape 2 3 8 16 --seed 0   # 生成输入与 golden（写到系统临时目录）
bash build.sh
# 用 aclnnInplaceRsqrt 单算子调用：输入/输出传同一块 device 内存，
# 跑完把 self 拷回主机，与 golden_out.bin 按 rtol=1e-3、atol=1e-3 比对
```

参考结果由 numpy 计算 `1/sqrt(x)` 后转 float16，可作为 golden。

## 6. 提交注意

- 提交前执行 `bash build.sh clean`，工程内不能留 `build/`、`*.o`、`*.log`、`__pycache__/`；
- 整个 `InplaceRsqrt` 目录复制到课程仓库个人目录下，个人目录中只放这一个算子工程；
- 不要在本工程或课程仓库执行 `git init`。
