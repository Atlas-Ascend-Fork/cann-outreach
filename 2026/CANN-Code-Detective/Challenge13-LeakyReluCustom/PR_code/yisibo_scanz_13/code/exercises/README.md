# exercises

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

4核AIV并行+每核单tile(4096)静态双缓冲；Compute用官方单指令AscendC::LeakyRelu原地完成(等价Muls+Max恒等式)；入口单次读totalLength并后置slope处理，使首条DataCopy提前发射、MTE2与标量尾部重叠；静态Tensor编程免队列、手写最小事件同步、tilingData GM直读。
