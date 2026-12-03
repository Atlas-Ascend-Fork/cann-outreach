# op_01_sub

提交团队: 电信研究院
提交者: gcw_97TbTvGV


## 算子实现介绍

本算子实现 z = x - y：host 侧从 info_x.tensors[0] 读取 shape/dtype，按 availableCoreNum
  均分切核；kernel 用 TQue/TPipe 双缓冲，按 CopyIn→Sub→CopyOut 流水逐 tile 搬运计算，支持
  float16、float32。
