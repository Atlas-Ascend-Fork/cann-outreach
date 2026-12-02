# challenge12_abscustom

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

多核均分（每核至少2048元素，(8,2048)启动8核）；免队列静态缓冲（LocalMemAllocator 替代 TPipe，省数百纳秒管理开销）；HardEvent 手工最小同步 + 原地 Abs 计算；单块快路径免循环判断；AIV_ONLY 核类型。平台 2.05/2.02 微秒。
