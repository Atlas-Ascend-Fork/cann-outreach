# expcustom

提交团队: 南方科技大学
提交者: Wenfeng Zhou


## 算子实现介绍

独立补全Exp算子host tiling与kernel：按dtype及平台资源多核切分、32字节对齐UB双缓冲、DataCopyPad处理尾块，调用AscendC::Exp。只修改生产源码，官方测试保持原样。CANNJudge提交1182644已2/2 PASS，两个测试点输出错误占比均0%。
