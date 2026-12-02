# LeakyReLU

提交团队: 南方科技大学
提交者: 梁晋轩


## 算子实现介绍

使用 Ascend C 实现 LeakyReLU，支持 FP32 和 FP16。负半轴斜率由 Host 通过 TilingData 下发，FP16 输入转为 FP32 计算后再转回。按 32 字节对齐分核和分块，非对齐尾块按有效字节数搬运。CANNJudge 官方评测 2/2 通过，两项输出错误占比均为 0.00%。

## 环境与执行

加载 CANN 9.0.0 或 9.1.0 的环境，目标芯片为 Ascend 910B。Python 样例需要 numpy 和 ml_dtypes。单元测试还需要本地 GoogleTest 源码（建议 1.14.0）、nlohmann/json 头文件（建议 3.11.3）及工具链的 tikicpulib。

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4
DEVICE_ID=0 bash build.sh -j4 -e
GTEST_SOURCE_DIR=/path/to/googletest NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include bash build.sh -j4 -u
```

`-e` 构建并运行模板自带的第一个 NPU 样例，再调用官方 sample.py 比对结果；它不等同于全部平台测试点。

`-u` 执行 host Tiling 测试和 tikicpulib kernel 数值测试。host 测试按字段检查 TilingData、模板键、核数和 workspace；kernel 测试直接生成正负输入并比较输出，包含 FP32/FP16、零斜率、负斜率、单元素、空张量、跨核尾块和多 tile，并检查输出后的保护区。测试不依赖外部二进制 fixture，也不跳过数值断言。

有限输入与有限斜率采用题目要求的 Max/Min/Mul/Add 计算。NaN/Inf 输入的传播语义未作为扩展支持目标。题目规定的输入形状为 (8, 2048)；额外的小尺寸和尾块用例用于检查实现边界。
