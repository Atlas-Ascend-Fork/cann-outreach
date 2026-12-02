# AscendC 自定义算子工程

包含 5 个 Ascend C 自定义算子，均基于 CANN toolkit 开发，数据格式 ND：

| 算子 | 输入 | 输出 | dtype | shape |
| --- | --- | --- | --- | --- |
| add_custom | x, y | z = x + y | float16 | 2 维 [N2, N1] |
| atanh_custom | x | z = atanh(x) | float16 | 4 维 [N4, N3, N2, N1] |
| gcd123 | self, other（满足 broadcast） | out = gcd(self, other) | float16 | 4 维，输出为 broadcast 后 shape |
| relu_custom | x | z = max(x, 0) | float16 | 4 维 [N4, N3, N2, N1] |
| inplace_rsqrt | self（原位） | self = 1/sqrt(self) | float16 | 4 维 [N4, N3, N2, N1] |

## 目录结构

```
ops/<op>/
  op_host/<op>.cpp           # 算子注册、shape 推导、tiling
  op_host/<op>_tiling.h      # tiling 数据结构
  op_kernel/<op>.cpp         # AI Core kernel
CMakeLists.txt
cmake/ops.cmake              # 批量构建逻辑
build.sh
```

## 编译

```bash
# 默认 ascend910b1
bash build.sh

# 指定芯片型号与 CANN 路径
bash build.sh ascend310p
# 或
cmake -B build -S . \
    -DSOC_VERSION=ascend910b1 \
    -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j$(nproc)
```

产物：`build/lib<op>.so`（host 侧）与 `build/lib<op>_kernel.so`（kernel 侧）。

## 部署与验证（Linux + CANN 环境）

```bash
export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build
# 用 ATC 模型转换或 acl 在线推理调用，例如：
atc --model=test.onnx --framework=5 --output=test \
    --soc_version=<soc> --op_ge_mode=1
```

## 说明

- 所有 kernel 均为向量化分片（双缓冲，TILE_LENGTH=4096，支持任意长度尾巴分片），无标量循环热点；
  gcd123 因 broadcast 无对应向量指令，采用 4 维索引映射逐元素计算。
- inplace_rsqrt 使用 `Rsqrt` 向量指令，输出通过 `SameAs` 绑定输入，结果直接覆盖 self。
- half 可精确表示 2048 以内整数，gcd123 按整数 gcd 语义计算后写回 half。
- 编译需在装有匹配版本 CANN toolkit 的 Linux 环境进行（含 CCE 编译器，随 toolkit 安装）。
