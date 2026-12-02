# lessequal

提交团队: 北京林业大学
提交者: FineL1


## 算子实现介绍

# 北京林业大学

## 团队信息

- 提交者: FineL1 ([L18931862188@163.com](mailto:L18931862188@163.com))
- 身份: 学生
- 单位: 北京林业大学

## 成员

- FineL1 (FineL1): 提交者, [L18931862188@163.com](mailto:L18931862188@163.com)

## 算子: LessEqualCustom

实现 Ascend C LessEqual 逐元素比较算子，支持 float16 / float32 输入数据类型，输出为 bool 类型。完成算子输入输出类型定义、输出形状推导以及 Tiling 数据配置；Kernel 侧采用 CopyIn → Compute → CopyOut 的流水处理方式，通过 TQue 和 LocalTensor 管理 UB 数据，并结合双缓冲优化数据搬运与计算效率。计算阶段采用 Compare + Select 数据通路，实现 y = (x1 &lt;= x2) 的逐元素比较，将比较结果转换为 0 / 1 的 bool 输出，最终将计算结果从 UB 搬回 GM，完成不同输入输出数据类型下的 LessEqual 算子开源仓规范化实现。

CANNJudge 测试已通过，验证结果为 PASS。
