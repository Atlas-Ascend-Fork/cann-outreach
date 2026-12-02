# Gcd123 自定义算子 (AscendC)

## 功能

求最大公约数算子：`out = gcd(self, other)`

| 项目 | 说明 |
| --- | --- |
| 输入 | `self`、`other`，均为 float16 / FORMAT_ND，4 维 shape `[N4,N3,N2,N1]`，二者满足 broadcast 关系 |
| 输出 | `out`，float16 / FORMAT_ND，shape 为 `broadcast(self, other)` 的结果 |
| 语义 | float16 输入截断为 int32 后取绝对值，辗转相除（欧几里得算法）求 GCD，结果转回 float16；`gcd(0,0)=0`。float16 值域 [-65504, 65504] 内整数可精确表示，GCD 结果不超出该范围 |

## 目录结构

```
gcd123/
├── CMakeLists.txt          # 构建配置 (算子包 RUN 形态, 芯片/CANN 路径参数)
├── build.sh                # 构建入口 (cmake 配置 + 编译 + 打包 + 安装)
├── README.md               # 本文件: 功能/环境/编译与验证说明
├── op_host/                # Host 侧实现
│   ├── CMakeLists.txt
│   ├── gcd123.cpp          # TilingFunc / InferShape / InferDataType / 算子原型注册
│   └── gcd123_tiling.h     # TilingData 结构定义与注册
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── gcd123.cpp          # 核函数 (broadcast 下标 + GATHER + 标量 GCD + DataCopy)
└── scripts/                # 辅助/验证脚本
    └── test_gcd123.py      # aclnn python 功能验证 (与 CPU 参考比对)
```

## 环境要求

- Linux x86_64 或 aarch64（NPU 开发/训练机）
- 已安装 CANN 工具链（默认路径 `/usr/local/Ascend/cann`）
- cmake >= 3.16
- 验证脚本额外需要：python3 + numpy + aclnn python 接口

## 编译

```bash
cd gcd123

# 一键构建: 编译 + 打 run 包 + 安装 (推荐)
./build.sh

# 只编译打包, 不安装
./build.sh --no-install
```

等价的手动 cmake 步骤：

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
export ASCEND_TENSOR_COMPILER_INCLUDE=$ASCEND_HOME_PATH/compiler/include
export LD_PRELOAD=$ASCEND_HOME_PATH/x86_64-linux/lib64/libmmpa.so   # aarch64 对应改路径

cmake -S . -B build_out \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_SOC_SERIES=ascend910b \
    -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann \
    -Dvendor_name=customize
cmake --build build_out --target binary -j$(nproc)
cmake --build build_out --target package -j$(nproc)

# 安装 run 包 (文件名随发行版/架构变化)
cd build_out
./custom_opp_$(grep ^ID= /etc/os-release | cut -d= -f2 | tr -d '"')_$(uname -m).run --quiet
```

## 验证

算子包安装后，用 NPU 运行：

```bash
python3 scripts/test_gcd123.py
```

验证场景为 4 维 broadcast：`self[2,1,4,32]` × `other[4,8,4,32]` → `out[2,8,4,32]`，
输出与 CPU 参考实现逐元素比对，全部一致打印 PASS。

## 按实际环境需修改的 3 处

1. **目标芯片**：`op_host/gcd123.cpp` 中 `AddConfig("ascend910b")`、顶层 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES`（或 `build.sh` 的 `SOC_SERIES`）必须三者一致。常见取值：`ascend910b`、`ascend910_93`、`ascend310p3`、`ascend910c`。
2. **CANN 安装路径**：非默认路径时 `export ASCEND_HOME_PATH=/your/cann/path` 后再运行 `build.sh`（或手动 cmake 时改 `-DASCEND_CANN_PACKAGE_PATH`）。
3. **核数**：`op_host/gcd123.cpp` 中 `GCD123_CORE_NUM`（默认 8），可按芯片 AIV 核数调整。

## 实现要点 (op_kernel/gcd123.cpp)

1. 多核切分：输出按 32 元素（1 向量）为块均分到 `GetBlockNum()` 个核。
2. broadcast：块内逐元素把输出线性下标拆成 4 维坐标 `(d0,d1,d2,d3)`，再按
   `idx = (d0%s0)*(s1*s2*s3) + (d1%s1)*(s2*s3) + (d2%s2)*s3 + (d3%s3)` 算出 self/other 的 GM 下标（某维为 1 时取模恒为 0，即广播复制）。
3. 数据流：标量核填 gather 下标 → `GATHER` 搬入 UB → 标量核逐元素 int32 GCD → `DataCopy` 写回（输出段在 GM 上连续）。
4. 尾块不足 32 元素时：GATHER 下标补 0 防越界，DataCopy 按实际 count 写回。
