# atanh 自定义算子

## 1. 算子功能

`atanh` 算子基于 Ascend C 编程框架实现，对输入张量 **按元素** 做反双曲正切计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | atanh（算子类型 Atanh，核函数入口 atanh，符合CANN"算子类型大驼峰、核函数小写下划线"命名规则） |
| 输入 | `x`：4维张量，shape `[N4, N3, N2, N1]`，数据类型 float16，数据格式 ND |
| 输出 | `y`：4维张量，shape 与输入相同 `[N4, N3, N2, N1]`，数据类型 float16，数据格式 ND |
| 实现方式 | Ascend C 高阶API `Atanh`；核函数采用 TPipe/TQue 三级流水（CopyIn → Compute → CopyOut），Host侧将输入按 BLOCK_DIM=8 个AI Core切分，每核再按 TILE_NUM=8 × BUFFER_NUM=2 分块 |

**重要约束**：

- AscendC 的 `Atanh` 接口要求输入值域保持在 `(-0.99, -0.001)` 或 `(0.001, 0.99)` 区间内，范围外的输入计算结果无效（见《Ascend C算子开发接口参考》Atanh章节）。测试时请在 ST 用例或脚本中控制输入范围。
- 本算子按官方样例的分块策略实现，建议输入的总元素个数可被 `BLOCK_DIM × TILE_NUM × BUFFER_NUM = 8×8×2 = 128` 整除（如 `[2,4,16,8]=1024`），否则末尾少量数据不会被计算。
- 本工程按课程要求将算子命名为 `atanh`，与内置算子同名。若部署环境存在内置 Atanh 算子，自定义算子包的加载优先级由 `vendors/config.ini` 控制，实际项目中建议改名为 `AtanhCustom` 等以避免同名冲突。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾AI处理器（本工程默认编译 Ascend 910B / 910，亦支持 310P / 310B，见 `op_host/atanh.cpp` 中 `AICore().AddConfig(...)`） |
| 操作系统 | Linux（x86_64 / aarch64） |
| CANN软件包 | CANN 8.0 及以上版本，已安装并正确配置环境变量 |
| 编译工具 | CMake ≥ 3.16、g++、Python 3、ccec 编译器（随CANN软件包提供） |

环境准备示例：

```bash
# 根据CANN实际安装路径执行环境脚本
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 查看NPU与处理器型号（如Ascend910B1）
npu-smi info
```

## 3. 工程结构

```
atanh/
├── CMakeLists.txt            # 构建配置（Host库、ops-info、kernel编译、安装目录汇集）
├── README.md                 # 本文档
├── build.sh                  # 构建入口脚本
├── op_host/
│   ├── atanh.cpp             # Host侧实现：算子原型注册、shape推导、Tiling实现
│   └── atanh_tiling.h        # Tiling数据定义（totalLength、tileNum）
├── op_kernel/
│   └── atanh.cpp             # Kernel侧Ascend C实现（y = atanh(x) 逐元素）
└── scripts/
    ├── atanh_case.json       # ST测试用例定义（msopst）
    ├── run_st_test.sh        # ST测试执行脚本
    ├── install.sh            # 算子包安装脚本（随安装包部署，勿直接在本机运行）
    ├── upgrade.sh            # 算子包升级脚本（随安装包部署）
    └── makeself.sh           # 自解压打包工具（生成.run安装包）
```

## 4. 编译命令

在算子工程根目录下执行：

```bash
# 默认：针对Ascend910B与Ascend910编译，并在build_out目录下生成
# 自定义算子安装包 custom_opp_<os>_<arch>.run
bash build.sh

# 指定CANN安装路径与目标处理器型号
ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
ASCEND_COMPUTE_UNIT="ascend910b" \
bash build.sh

# 编译并部署算子包到OPP算子库（默认安装到 /usr/local/Ascend/opp/vendors/customize）
bash build.sh install

# 清理编译产物
bash build.sh clean
```

编译成功后主要产物（位于 `build_out/`）：

- `custom_opp_<os>_<arch>.run`：自定义算子安装包；
- `staging/packages/vendors/customize/`：安装目录内容，包括
  - `op_proto/lib/.../libcust_opsproto_rt2.0.so`（算子原型库）
  - `op_impl/ai_core/tbe/op_tiling/liboptiling.so`（Tiling库）
  - `op_impl/ai_core/tbe/config/<soc>/aic-<soc>-ops-info.json`（算子信息）
  - `op_impl/ai_core/tbe/kernel/<soc>/atanh_entry.o`（kernel二进制）
  - `op_impl/ai_core/tbe/customize_impl/dynamic/atanh.cpp`（kernel源码包）

也可手动分步执行：

```bash
cmake -B build_out -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/latest \
      -DASCEND_COMPUTE_UNIT=ascend910b
cmake --build build_out -j16
cmake --install build_out
```

## 5. 验证方法

### 5.1 部署算子包

```bash
# 方式一：build.sh一键编译并部署
bash build.sh install

# 方式二：手动执行安装包（需已部署NPU环境）
cd build_out
./custom_opp_<os>_<arch>.run
# 若通过 --install-path=<path> 指定了安装目录，使用算子前需执行：
# source <path>/vendors/customize/bin/set_env.bash
```

### 5.2 ST测试（msopst，需NPU硬件环境）

使用 `scripts/` 下的测试脚本与用例定义文件：

```bash
# 默认在Ascend910B1上执行
bash scripts/run_st_test.sh

# 指定处理器型号
bash scripts/run_st_test.sh Ascend910B1
```

脚本内部调用 CANN 开发套件的 `msopst` 工具，用例输入为 shape `[2,4,16,8]` 的 float16/ND 张量（取值范围 `(0.001, 0.99)`，满足Atanh接口值域约束）。执行成功后会打印类似如下结果：

```
- test case count: 1
- success count: 1
- failed count: 0
```

详细报告见 `build_out/st_<soc>/<时间戳>/st_report.json`。

### 5.3 结果参考

可在框架或ACL调用侧将算子输出与参考实现比对，例如 numpy：

```python
import numpy as np
golden = 0.5 * np.log((1 + x) / (1 - x))   # x为(0.001, 0.99)内的float16输入
```

## 6. 参考文档

- 《CANN Ascend C 自定义算子开发指南》——快速上手（算子工程创建、编译部署、ST测试）
- 《Ascend C 算子开发接口参考》——Atanh / GetAtanhMaxMinTmpSize 等接口说明
- 昇腾社区 gitee 样例仓 `ascend/samples`（AddCustomSample/FrameworkLaunch）
