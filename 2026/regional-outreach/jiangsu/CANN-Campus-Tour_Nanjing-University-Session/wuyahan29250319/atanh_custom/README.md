# AtanhCustom 算子工程

基于 Ascend C（CANN）框架开发的反双曲正切自定义算子 **atanh**（算子类型 `AtanhCustom`）。

## 一、算子功能

对输入张量逐元素计算反双曲正切：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | atanh（原型注册名 AtanhCustom） |
| 输入 | 1 个：`x`，float16，ND 格式 |
| 输出 | 1 个：`y`，float16，ND 格式 |
| Shape | 4 维 `[N4, N3, N2, N1]`，输出与输入同 shape |
| 取值范围 | 定义域为 `\|x\| < 1`，超出域的结果无数学意义 |
| 实现方式 | Kernel 侧用 `Adds` + `Div` + `Ln` + `Muls` 组合实现，8 个 AI Core 并行 + 双缓冲流水 |

说明：atanh 是逐元素运算，与维度排列无关，Host 侧按 `[N4, N3, N2, N1]` 展平后的元素总数做切分（多核分段 + 核内 tile 分块），无需感知具体维度。

## 二、适用环境

- 操作系统：Linux（aarch64/x86_64 均可）
- CANN Toolkit：8.0 及以上版本，已通过 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` 导出 `ASCEND_HOME_PATH`
- 目标芯片：Ascend910B1（默认，可用 `-DSOC_VERSION=` 覆盖；op_host 中已声明支持 ascend910b / ascend910 / ascend310p）
- 依赖工具：CMake ≥ 3.16、GCC（支持 C++17）、Python 3 + NumPy（仅验证脚本需要）

## 三、目录结构

```
atanh_custom/
├── op_host/            # Host 侧
│   ├── atanh.cpp               # 算子原型注册、InferShape/InferDataType、TilingFunc
│   └── atanh_tiling.h          # Tiling 数据结构（Host/Kernel 共享）
├── op_kernel/          # Kernel 侧
│   └── atanh.cpp               # Ascend C 核函数实现
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py             # 生成测试输入与参考结果
│   ├── verify_result.py        # 比对算子输出与参考结果
│   └── check_template.sh       # 工程目录六项模板自检
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 四、编译命令

```bash
# 1. 导出 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 构建（默认 Release，可传 Debug）
./build.sh            # 或 ./build.sh Release
```

产物位于 `build/`：

- `libatanh_custom_host.so` —— Host 侧算子原型与 Tiling
- `libatanh_custom_kernel_fp16.so` —— float16 版 Kernel 核函数

如需指定其他芯片型号：

```bash
cmake -S . -B build -DSOC_VERSION=Ascend310P3 && cmake --build build -j
```

注意：不要把 `build/` 目录或编译产物提交到交付仓库；提交前可执行 `bash scripts/check_template.sh` 自检。

## 五、验证方法

算子输出 `y.bin` 后，用 scripts 下的脚本与 NumPy 参考结果比对（需要在装有 CANN 的 Linux 环境按算子调用方式执行核函数，此处提供数据与结果校验环节）：

```bash
# 1. 生成输入与参考结果（默认 32768 个元素，取值范围 (-0.99, 0.99)）
python3 scripts/gen_data.py --shape 4 128 32 64 --out-dir output
#    也可用 --length 32768 指定元素总数，或 --bound 0.9 调整取值上界

# 2. 运行算子得到 output/y.bin（按所在环境的算子调用方式，如 msopst / acl 单算子调用）

# 3. 比对输出与参考结果
python3 scripts/verify_result.py --output output/y.bin --golden output/golden.bin
#    默认容差 rtol=atol=1e-3，全部通过输出 PASS，退出码 0

# 4. 工程目录结构自检（六项模板）
bash scripts/check_template.sh
```

验证要点：float16 精度下与 NumPy `arctanh` 参考值在 rtol/atol=1e-3 内一致；测试输入严格取自 atanh 定义域 `(-1, 1)`。
