# challenge12_abscustom

提交团队: 奶龙
提交者: Nailong


## 算子实现介绍

基于 Ascend C 多核向量化实现 Abs 算子：通过 PlatformAscendC::GetCoreNumAiv() 动态切分，DataCopyPad + 256B 对齐安全处理非对齐尾块，支持 float16/float32，CANNJudge 评测 Pass（precision_ratio=1.0）。
