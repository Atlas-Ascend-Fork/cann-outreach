# add_custom 算子（Ascend C）

逐元素加法算子：**z = x + y**

## 算子规格

| 项 | 说明 |
|---|---|
| 算子名 | `add_custom` |
| 数学公式 | z = x + y（逐元素） |
| 输入 | x, y：2 维 ND 张量 `[N2, N1]`，`float16` |
| 输出 | z：2 维 ND 张量 `[N2, N1]`，`float16` |
| 实现框架 | Ascend C（CANN） |
| 支持平台 | Ascend 910B（`ascend910b`）、310 系列（`ascend310p`） |

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom_tiling.h       # Tiling 数据结构（host/device 共享）
│   └── add_custom_tiling.cpp     # host 侧 Tiling（TIK 接口，含 shape/dtype 校验）
├── op_kernel/
│   └── add_custom.cpp            # kernel（昇腾 C：M 块搬运 + V 块向量计算）
├── scripts/
│   └── init_env.sh               # CANN 环境变量初始化
├── build.sh                      # 一键编译脚本（推荐）
├── CMakeLists.txt                # CMake 备选构建
└── README.md
```

## 编译命令

环境：Linux + 已安装 CANN toolkit 的昇腾开发/推理服务器。

```bash
cd add_custom

# 方式一：一键脚本（默认 ascend910b，可指定平台）
./build.sh              # 910B
./build.sh ascend310p   # 310 系列

# 方式二：手动执行 ccec
source scripts/init_env.sh

ccec -c op_kernel/add_custom.cpp \
    -o build/add_custom.o \
    -D__DAV_C__ \
    -DCONFIG_PLATFORM=ascend910b \
    -I$ASCEND_HOME_PATH/include \
    -I$ASCEND_HOME_PATH/ascendc/include \
    -I$ASCEND_HOME_PATH/kernelsrc/common \
    -Iop_host

ccec -shared build/add_custom.o -o build/libadd_custom.so

# 方式三：CMake
cmake -B build -DASCEND_HOME_PATH=$ASCEND_HOME_PATH
cmake --build build
```

产物：`build/libadd_custom.so`（kernel 动态库，供 TIK/ATE 框架加载）。

## 实现要点

1. **分段搬运**：UB 单 buffer 上限为 `MAX_COPYSIZE`（头文件按目标平台定义，
   910A 512KB / 910B 256KB），按 `MAX_COPYSIZE / sizeof(half)` 个元素分段处理，
   尾段不足批量时按实际长度搬运。
2. **流水线同步**：M 块负责 `DataCopyIn` / `DataCopyOut`，V 块负责 `BinaryAdd`，
   通过 `SetFlag` / `WaitFlag`（M_V / V_M，block = BLOCK_M0）同步，保证
   "搬运完成 → 计算 → 搬出"的顺序。
3. **元素总数传递**：host Tiling 将 `N2*N1`（元素个数）写入 GM，kernel 入口
   用 `AscendC::DataCopy` 读回。
4. **形状校验**：2D ND / FP16 / x,y,z 同形——在 host 侧 Tiling 完成。
   逐元素运算在连续内存上等价于一维处理，kernel 无需感知维度。

## 注意事项

- 本代码基于 CANN 8.x 的 Ascend C 标准模板编写；`op_host/add_custom_tiling.cpp`
  中的 TIK 注册宏在不同 CANN 版本可能略有差异，如编译报错，请以本机
  `${ASCEND_HOME_PATH}/include/tikcpp` 头文件为准微调。
- 移植到其他平台（910A / 310P 等）时只需改 `CONFIG_PLATFORM`；`MAX_COPYSIZE`
  由头文件按平台自动定义，分段逻辑无需修改。
- `ccec` 仅支持 Linux（x86_64 / aarch64），Windows 下无法编译，需将本目录
  拷贝到装有 CANN 的 Linux 环境构建。
