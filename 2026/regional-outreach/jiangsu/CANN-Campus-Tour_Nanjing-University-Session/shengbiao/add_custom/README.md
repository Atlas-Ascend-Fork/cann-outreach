# add_custom 自定义算子（Ascend C）

## 一、算子功能

`add_custom` 是一个使用 Ascend C 编程语言实现的逐元素加法自定义算子：

- 数学公式：`z = x + y`
- 输入 `x`、`y` 与输出 `z` 均为张量，逐元素相加
- 数据类型：`float16`
- 数据格式：`ND`
- Shape：2 维，`[N2, N1]`（如 `[4, 1024]`）

## 二、目录结构

```
add_custom/
├── CMakeLists.txt          # 构建配置（算子包名 add_custom，TYPE RUN）
├── build.sh                # 构建入口脚本
├── README.md               # 本说明文档
├── op_host/                # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt      #   host 侧构建配置（code_gen / optiling / opapi）
│   ├── add_custom.cpp      #   算子定义（OpDef）、TilingFunc、InferShape/InferDataType
│   ├── add_custom_tiling.h #   Tiling 数据结构体 AddCustomTilingData
│   └── tiling_key_add_custom.h  # TilingKey 模板声明（float16）
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt      #   kernel 侧构建配置
│   └── add_custom.cpp      #   Ascend C 核函数：多核分块 + TQue 流水，Add(z, x, y)
└── scripts/                # 辅助脚本及测试/验证脚本
    ├── test_aclnn_add_custom.cpp  # aclnn 两段式接口验证程序（自生成数据并逐元素比对）
    ├── build_test.sh       #   编译验证程序（链接已安装的算子包）
    └── run_test.sh         #   验证入口：安装算子包 -> 编译 -> 运行比对
```

## 三、适用环境

- 操作系统：Linux（EulerOS / CentOS / Ubuntu 等）
- 硬件：Ascend 910B（`ascend910b`），可通过 `-DASCEND_COMPUTE_UNIT` 覆盖
- 软件：
  - CANN 8.x 工具包（包含 Ascend C 开发套件，即 `ASC` CMake 包）
  - CMake ≥ 3.16
  - g++（支持 C++17）
- 环境加载（编译与运行前）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 若 CANN 安装在 /usr/local/Ascend/cann：
source /usr/local/Ascend/cann/set_env.sh
```

## 四、编译

```bash
cd add_custom
bash build.sh            # 默认 8 线程，soc=ascend910b
```

选项：

| 选项 | 说明 |
| --- | --- |
| `-h, --help` | 打印帮助 |
| `-j[n]` | 编译线程数（默认取 CPU 核数，上限 8） |
| `--make_clean` | 清理 build/ 构建产物 |
| `-t, --test` | 构建完成后自动执行验证（需要 NPU） |

构建产物位于 `build/` 目录：

- kernel 二进制：`build/op_kernel/ascendc_kernels/binary/<soc>/*.o`
- 动态库：`libcust_optiling.so`（tiling）、`libcust_opapi.so`（aclnn 接口）
- 算子安装包：`add_custom_opp_*.run`

## 五、验证方法

一键验证（先构建，或直接执行）：

```bash
bash scripts/run_test.sh      # 或 bash build.sh -t
```

流程说明：

1. 加载 CANN 环境（`set_env.sh`），未加载时自动探测；
2. 若算子包未安装（`$ASCEND_HOME_PATH/opp/vendors/add_custom` 不存在），自动执行 `sh add_custom_opp_*.run --install` 安装；
3. 编译 `scripts/test_aclnn_add_custom.cpp`（链接 `libcust_opapi.so` 与 CANN 的 `libascendcl/libnnopbase/libopapi`）；
4. 运行验证程序：
   - 生成 2 维 `[4, 1024]`、float16、ND 的随机输入 x、y（固定种子）并上载；
   - 调用 `aclnnAddCustomGetWorkspaceSize` + `aclnnAddCustom` 执行算子；
   - 回拷结果 z，与 host 端按已上传 half 值计算的 `x + y` 逐元素比对（容差 0.01）；
   - 全部一致输出 `[PASS] / === PASSED ===`（返回码 0），否则输出失配明细（返回码 1）。

## 六、说明与限制

- 算子仅支持 `float16` 数据类型、`ND` 数据格式、2 维形状 `[N2, N1]`；
- 输入元素总数建议能被 128 整除（启动核数 8 × 单核分块数 8 × 队列缓冲 2），测试形状 `[4, 1024]`（4096 个元素）满足该约束；
- 默认以 8 个 AIV 核并行执行（`SetBlockDim(8)`），kernel 采用 TQue 双缓冲流水；
- 验证需要可用的 NPU 设备与已配置的 CANN 运行环境。
