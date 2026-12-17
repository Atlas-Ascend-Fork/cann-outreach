# lessequal

提交团队: 瑞达房产中介
提交者: 王必军


## 算子实现介绍

实现同shape的float32/float16逐元素LessEqual比较，输出每元素1字节bool。Host依据平台AIV核数和UB容量进行128元素对齐切分，kernel使用DataCopyPad搬入双输入，以Compare(LE)生成掩码，再经Select和Cast输出0/1。比较阶段保留原始输入精度，采用队列同步与UB临时缓冲；未使用用例匹配、旧输出或host代算。提交1979843已通过官方两个精度点。当前不宣称支持广播。
