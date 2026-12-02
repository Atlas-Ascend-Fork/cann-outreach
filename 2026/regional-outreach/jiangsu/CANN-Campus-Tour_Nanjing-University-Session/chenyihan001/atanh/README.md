# atanh 自定义算子（Ascend C）

## 功能说明

实现逐元素反双曲正切算子 `y = atanh(x)`：

| 项 | 规格 |
|---|---|
| 输入 / 输出 | 1 入 1 出 |
| 数据类型 | float16 |
| 数据格式 | ND |
| 输入形状 | 4 维 `[N4, N3, N2, N1]`（ND 连续存储，按总元素数摊平处理） |
| 开发框架 | Ascend C（TBE / AI Core Vector 路线） |
| 核心实现 | Ascend C 高阶 API `Atanh(dst, src, sharedTmpBuffer, calCount)` |

多 AI Core 均分数据、尾块归最后一核；Kernel 采用 `DataCopy → Atanh → DataCopy`
三段式流水线，`TQue` 双缓冲重叠搬运与计算；`Atanh` 高阶 API 所需临时空间由
Host 侧 Tiling 通过 `GetAtanhMaxMinTmpSize` 计算并预留。

## 目录结构

| 名称 | 类型 | 用途 |
|---|---|---|
| `op_host` | 文件夹 | Host 侧实现及必要的 tiling 文件 |
| `op_kernel` | 文件夹 | Kernel 侧实现 |
| `scripts` | 文件夹 | 必要辅助脚本和测试或验证脚本 |
| `build.sh` | 文件 | 构建入口 |
| `CMakeLists.txt` | 文件 | 构建配置 注意大小写 |
| `README.md` | 文件 | 功能 环境 编译与验证说明 |

文件明细：

```
atanh_op/
├── op_host/
│   ├── atanh_tiling.h    # TilingData 定义与注册（op_host/op_kernel 共用）
│   └── atanh.cpp         # TilingFunc 切分 + InferShape/InferDataType + OpDef 注册
├── op_kernel/
│   └── atanh.cpp         # Ascend C Kernel（三段式流水线 + Atanh 高阶 API）
├── scripts/
│   └── test_atanh.py     # NPU vs CPU 精度验证脚本
├── build.sh              # 一键构建
├── CMakeLists.txt        # 构建配置
└── README.md
```

## 环境要求

- 已安装 CANN 的 Linux 机器（Atlas 300I Duo / Atlas 800 训练服务器等，
  按实际芯片选择 SoC，如 `Ascend910B1`、`Ascend310P1`）
- CANN 版本：8.x（CANN 8.0 RC1 及以上）
- 工具链：CMake ≥ 3.10、GCC（随 CANN 环境提供）
- 验证脚本另需与 CANN 匹配的 `torch` + `torch_npu`

## 编译

```bash
# 1) 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 构建（参数为 SoC，默认 Ascend910B1）
cd atanh_op
./build.sh Ascend910B1

# 产物
#   build/kernel/atanh.o           # Ascend C Kernel 目标文件
#   build/libcust_atanh_host.so    # Host 侧 Tiling + 算子注册库
```

手动编译等效命令（不依赖 CMake）：

```bash
aicpu_compiler --soc=Ascend910B1 \
    -I $ASCEND_HOME_PATH/include -I op_host -I op_kernel \
    --std=c++14 --opt=3 \
    -o kernel/atanh.o op_kernel/atanh.cpp

g++ -shared -fPIC -std=c++14 \
    -o libcust_atanh_host.so op_host/atanh.cpp \
    -I $ASCEND_HOME_PATH/include -I op_host \
    -L $ASCEND_HOME_PATH/lib64 -lopdef -ltiling_base -lge_common -lgraph
```

> 若要打包成可直接调用的自定义算子包（含 `atanh_proto.bin`、`TilingKey.json` 等），
> 建议用官方脚手架 `msopgen --create --path=./ --name=atanh` 生成工程后，
> 将本工程的 `op_host/`、`op_kernel/` 源码替换进去再构建。

## 验证

```bash
# 自定义算子部署到运行环境后执行
python scripts/test_atanh.py
```

脚本用 4 组 4 维形状（常规 / 大形状 / 非核数整数倍 / 极小形状）在 NPU 上运行
`atanh`，与 CPU 参考结果逐元素比对（float16，rtol/atol = 1e-2），
全部通过时退出码为 0。

## 注意事项

1. **输入值域约束**：硬件 `Atanh` 高阶 API 的有效输入范围为
   `(-0.99, -0.001) ∪ (0.001, 0.99)`，超出范围结果为 inf/NaN。
   如需全值域 `[-1, 1]` 严格正确，可改用基础算子组合
   `0.5 * (log(1+x) - log(1-x))` 实现。
2. **版本差异**：CANN 8.x 中 `GetAtanhMaxMinTmpSize` 第一参数为 `ge::Shape`，
   新版本为 `AscendC::TensorShape`，如编译报错按提示调整该处构造即可
   （`op_host/atanh.cpp` 中已加注释）。
3. `op_host` 链接库名（`opdef`/`tiling_base`/`ge_common`/`graph`）
   随 CANN 版本可能略有差异，以工具包 `lib64` 目录实际内容为准。
