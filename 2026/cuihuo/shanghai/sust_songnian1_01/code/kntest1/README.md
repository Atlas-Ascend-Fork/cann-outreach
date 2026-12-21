# kntest1

提交团队: 苏州科技大学
提交者: songnian1


## 算子实现介绍

一、本次提交概况
本次提交为 CANNJudge 平台“昇腾基础知识题”的理论答题提交，共包含 10 道题目。本任务为纯理论考核，不涉及具体算子代码编写，旨在检验昇腾基础架构与大模型推理相关的核心理论知识。  
二、答题内容总结
昇腾架构与 CANN 基础（第 1–4 题）：明确了 AI Core 计算单元由 Scalar、Cube、Vector 组成；辨析了算子在数学领域的广义概念（非仅指卷积）；掌握了异构计算“使能多元算力，实现算力最大化”的核心价值及 CANN（Compute Architecture for Neural Networks）的全称。  
大模型推理与性能优化（第 5–9 题）：区分了反映“打字速度”的性能指标 TPOT；梳理了 Prefill 阶段（处理完整 Prompt，偏计算密集型）与 Decode 阶段（逐步生成，偏访存密集型及调度开销）的特征与 Profiling 瓶颈差异；确认了 FP16 量化至 INT8（W8A8）理论上可节省 2 倍显存，以及 Transformer Attention 机制中 Q（查询）、K（键）、V（值）的直觉含义。  
AI 基础概念（第 10 题）：理清了 AI 包含 ML、ML 包含 DL 的三者层级包含关系。
