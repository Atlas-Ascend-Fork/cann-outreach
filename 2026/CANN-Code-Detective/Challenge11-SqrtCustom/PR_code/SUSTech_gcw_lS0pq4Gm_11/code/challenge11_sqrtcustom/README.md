# challenge11_sqrtcustom

提交团队: 南方科技大学
提交者: Wenfeng Zhou


## 算子实现介绍

独立补全Sqrt算子host tiling与kernel：按dtype和平台资源分配多核，UB双缓冲、DataCopyPad搬运和AscendC::Sqrt计算。只修改生产源码，官方测试保持原样。CANNJudge提交1182553已4/4 PASS，四个测试点输出错误占比均0%。
