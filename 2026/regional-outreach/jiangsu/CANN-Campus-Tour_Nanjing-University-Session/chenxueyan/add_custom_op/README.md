# add_custom 自定义算子（Ascend C）

基于 **Ascend C** 编程语言的自定义算子工程。算子 `add_custom` 对两个输入张量 `x`、`y` 执行**逐元素加法**，输出 `z`，数学公式：

```
z = x + y
```

## 1. 算子功能

- **算子名称**：`add_custom`
- **计算逻辑**：`z = x + y`，逐元素相加
- **输入**：`x`、`y`，shape 为 2 维 `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- **输出**：`z`，shape / dtype / format 与输入一致
- **实现方式**：ND 格式逐元素加无需格式转换；host 侧 tiling 将张量按一维元素流切分为若干 block，kernel 侧单核逐 block 完成"读 x、读 y、MAdd 相加、写 z"

### 接口说明

| 名称 | 方向 | Shape | 数据类型 | 数据格式 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| x | 输入 | [N2, N1] | float16 | ND | 加数 |
| y | 输入 | [N2, N1] | float16 | ND | 加数 |
| z | 输出 | [N2, N1] | float16 | ND | 结果，z = x + y |

## 2. 适用环境

| 项目 | 说明 |
| :--- | :--- |
| 硬件平台 | 昇腾 Ascend 310B / 910B 等支持 Ascend C 的 AI 处理器 |
| 软件平台 | CANN 8.x（ascend-toolkit 已安装，`ASCEND_HOME` 已正确配置） |
| 验证环境 | Python 3 + `torch` + `torch_npu` + `numpy` |

## 3. 工程目录结构

```
add_custom_op/
├── CMakeLists.txt            # 构建配置（host 侧动态库）
├── build.sh                  # 构建入口（ccec 编译 tiling/kernel + cmake）
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── include/
│   │   ├── add_custom.h          # 算子接口声明（InferShape / Tiling）
│   │   ├── add_custom_defines.h  # 宏定义（block 长度、元素字节数）
│   │   └── add_custom_tiling.h   # tiling 数据结构（host 侧）
│   └── src/
│       ├── add_custom.cpp        # InferShape 实现
│       ├── add_custom_tiling.cpp # Tiling 计算实现
│       └── register_op.cc        # 算子注册
├── op_kernel/              # Kernel 侧实现
│   ├── add_custom.cc       # Ascend C kernel 主体
│   └── add_custom_tiling.h # tiling 数据结构（kernel 侧副本）
└── scripts/                # 辅助 / 验证脚本
    ├── get_libpath.sh      # 定位 CANN toolkit 安装路径
    └── test_add_custom.py  # 功能验证脚本
```

## 4. 编译方法

### 4.1 一键构建

```bash
cd <add_custom_op 目录>
bash build.sh
```

构建流程：

1. `ccec` **host 模式**（`-DTILING`）编译 `op_host/src/add_custom_tiling.cpp`，生成 tiling 目标文件 `out/add_custom_tiling.o` 及 `tiling_data.h`；
2. `ccec` **device 模式**编译 `op_kernel/add_custom.cc`，生成 kernel 目标文件 `out/add_custom.o`；
3. `cmake` 编译 host 侧动态库 `out/host_build/libadd_custom_host.so`（InferShape + 算子注册 + tiling 目标文件）；
4. 自动拷贝产物：
   - `libadd_custom_host.so` → `$CANN_PATH/opp/custom/op_host/`
   - `add_custom.o` → `$CANN_PATH/opp/custom/op_kernel/`

> `out/` 为构建时生成的中间产物目录，交付工程中不包含。

### 4.2 分步手动构建

```bash
CANN_PATH=$ASCEND_HOME/ascend-toolkit/latest
CCEC=$CANN_PATH/tools/compiler/ccec_compiler/bin/ccec
cd add_custom_op && mkdir -p out && cd out

# 1) tiling（host 模式）
$CCEC -DTILING --run_mode=host --save_tm_file=tiling_data.h \
    -I$CANN_PATH/include -I$CANN_PATH/include/bestuppi \
    -I../op_host/include \
    -o add_custom_tiling.o ../op_host/src/add_custom_tiling.cpp

# 2) kernel（device 模式）
$CCEC --run_mode=device --save_tm_file=tiling_data.h \
    -I$CANN_PATH/include -I$CANN_PATH/include/bestuppi \
    -I../op_kernel -I../op_host/include \
    -o add_custom.o ../op_kernel/add_custom.cc

# 3) host 侧动态库
cmake -S .. -B host_build -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH=$CANN_PATH -DTILING_O_PATH=$(pwd)/add_custom_tiling.o
cmake --build host_build --parallel

# 4) 拷贝产物
mkdir -p $CANN_PATH/opp/custom/op_host $CANN_PATH/opp/custom/op_kernel
cp host_build/libadd_custom_host.so $CANN_PATH/opp/custom/op_host/
cp add_custom.o $CANN_PATH/opp/custom/op_kernel/
```

## 5. 验证方法

```bash
# 1) 指定自定义算子目录
export ASCEND_CUSTOM_OPP_PATH=$ASCEND_HOME/ascend-toolkit/latest/opp/custom

# 2) 运行验证脚本
python scripts/test_add_custom.py
```

验证逻辑：

- 构造 2 维 float16 张量 `x`、`y`（如 `[4, 4]`、`[1, 1024]`、`[16, 4096]`）并迁移到 NPU；
- 调用自定义算子 `torch_npu.npu_add_custom(x, y)` 得到 `z`；
- 与 CPU 参考结果 `x + y` 做 `torch.allclose(rtol=1e-2, atol=1e-2)` 比对（fp16 容差）。

预期输出（每个 shape 一行 PASS）：

```
[INFO] shape=[4, 4] max_abs_diff=0.000000 PASS
[INFO] shape=[1, 1024] max_abs_diff=0.000000 PASS
[INFO] shape=[16, 4096] max_abs_diff=0.000000 PASS
[PASS] add_custom 算子验证通过
```

## 6. 注意事项

- 本算子仅支持 **2 维 `[N2, N1]`、float16、ND** 输入；其他 dtype / format 会在 host 侧 InferShape 中打印告警。
- 工程交付目录不包含 `.git` 等 Git 元数据、缓存、编译产物、日志、压缩包及无关文件；未执行 `git init`。
- 测试脚本统一位于 `scripts/`，不另建 `test/` 或 `tests/` 目录。
