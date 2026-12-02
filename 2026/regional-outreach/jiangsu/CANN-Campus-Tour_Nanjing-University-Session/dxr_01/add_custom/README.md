# add_custom 自定义算子

基于 **Ascend C** 语言开发的自定义算子 `add_custom`，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

## 1. 算子说明

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 算子功能 | 逐元素加法 z = x + y |
| 输入 | x、y |
| 输出 | z |
| Shape | 2 维，如 [N2, N1]；x、y shape 必须一致，z 与 x 相同 |
| 数据类型 | float16（x、y、z 均为 float16） |
| 数据格式 | ND |

## 2. 工程结构

```
add_custom/
├── CMakeLists.txt              # 顶层构建配置 (host 库 + kernel 库)
├── build.sh                    # 构建入口脚本
├── README.md                   # 本文件
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt          # host 侧构建配置
│   ├── add_custom.cpp          # 算子原型信息实现 (opapi C++ 接口: shape/类型/格式推导与检查)
│   ├── add_custom_tiling.cpp   # tiling 实现 (计算量按 AIV 核平铺)
│   └── add_custom_tiling.h     # tiling 数据结构 (host 与 kernel 共享)
├── op_kernel/                  # Kernel 侧实现
│   └── add_custom.cpp          # Ascend C kernel (GM<->UB 数据搬运 + 向量 Add 计算)
└── scripts/                    # 辅助脚本与测试/验证脚本
    ├── gen_ops_info.py         # 生成算子原型 (op_proto.pb)
    ├── test_add_custom.py      # 功能测试脚本 (NPU 调用算子并与 CPU 参考值对比)
    └── verify_add_custom.py    # 验证脚本 (完整验证并输出验证报告)
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux (x86_64 / aarch64) |
| CANN 工具包 | 8.0 及以上版本（含 bisheng 编译器与 opapi 接口） |
| 芯片 | Ascend 910 系列（da_8000 架构，如 910B / 910C）；如使用其他芯片，需调整 `CMakeLists.txt` 中 bisheng 编译参数 `-mcpu` |
| Python | 3.x（算子原型生成 / 测试 / 验证脚本） |
| 测试依赖 | torch + torch_npu（仅测试/验证需要，构建不需要） |

## 4. 编译方法

### 4.1 环境准备

```bash
# 安装 CANN 工具包后, 加载环境变量 (路径以实际安装位置为准)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 4.2 一键构建

```bash
cd <工程根目录>
./build.sh
# 若脚本可执行位丢失, 也可执行: bash build.sh
```

构建完成后，算子包位于 `build/opkg/`：

```
build/opkg/
├── bin/add_custom.so             # kernel 库 (Ascend C, bisheng 编译)
├── lib/libadd_custom.so          # host 库 (opinfo + tiling)
└── op_proto/add_custom_proto.pb  # 算子原型
```

### 4.3 手动分步构建

```bash
# 1. 生成算子原型 (生成于工程根目录 op_proto/)
python3 scripts/gen_ops_info.py <工程根目录> $ASCEND_HOME_PATH

# 2. 编译 host 库与 kernel 库
mkdir -p build && cd build
cmake .. -DASCEND_HOME_PATH=$ASCEND_HOME_PATH
make -j

# 3. 组装算子包
OPKG_DIR=<工程根目录>/build/opkg
mkdir -p $OPKG_DIR/bin $OPKG_DIR/lib $OPKG_DIR/op_proto
cp build/bin/add_custom.so            $OPKG_DIR/bin/
cp build/lib/libadd_custom.so         $OPKG_DIR/lib/
cp build/op_proto/add_custom_proto.pb $OPKG_DIR/op_proto/
```

## 5. 验证方法

### 5.1 注册算子包

```bash
export ASCEND_CUSTOM_OPP_PKG0=<工程根目录>/build/opkg
```

### 5.2 功能测试

```bash
python3 scripts/test_add_custom.py
```

脚本在 NPU 上调用算子，覆盖多种 2 维 shape（含非 32 字节对齐 shape），并与 CPU 参考值对比（float16 精度容差 atol=1e-2、rtol=1e-3）。全部通过时输出：

```
[SUMMARY] 5/5 个测试用例通过
```

### 5.3 完整验证

```bash
python3 scripts/verify_add_custom.py
```

脚本执行环境检查、功能正确性、输出属性（shape / dtype）与输入约束检查，并输出逐项验证报告；全部通过时输出“验证通过”。

## 6. 注意事项

- 本算子仅支持 float16 / ND / 2 维输入，超出约束时 host 端（opinfo）会报错拒绝执行。
- float16 为半精度浮点，与参考值对比时使用 atol=1e-2 / rtol=1e-3 容差。
- 构建过程会在工程根目录生成 `op_proto/` 目录，并在 `build/` 目录生成编译产物；两者均为构建期产物，交付前可删除。
- 测试/验证脚本依赖 NPU 设备与 torch_npu 环境；在无 NPU 环境下仅可构建，无法运行测试。
