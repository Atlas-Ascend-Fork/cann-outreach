# logaddexp

提交团队: 瑞众人寿保险有限责任公司
提交者: 吴先生


## 算子实现介绍

核心实现：两条输入队列 +输出队列+临时 TBuf; Init（核偏移、GM 绑定、UB 分配）、COpyIn、 Compute （max（X,y）+Ln（1+exp（-｜x-YI）））、CopyOut、Process；对齐块走 Datacopy、尾块走 DatacopyPad;由 dtype 推 typesize/tilingKey、由 shape 求 totalNum、核切分 blockFactor（向上 32B 对齐）、UB 切分 ubFactor、SetBlockDim、 workspace.
