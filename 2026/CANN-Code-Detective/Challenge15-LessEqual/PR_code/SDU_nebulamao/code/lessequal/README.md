# lessequal

提交团队: 上海杉达学院
提交者: nebulamiao


## 算子实现介绍

Compare(LE)+Select 得到 1/0 再 Cast 为 bool(uint8)（float 先转 half 再转 uint8）；计算长度按完整 repeat 向上取整、输出队列按 1 字节分配，ubFactor 对齐 128 个元素；DataCopyPad 处理尾块，双缓冲。
