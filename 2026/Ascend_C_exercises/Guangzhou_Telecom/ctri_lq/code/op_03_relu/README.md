# op_03_relu

提交团队: 电信研究院
提交者: gcw_97TbTvGV


## 算子实现介绍

新增 Relu 自定义算子：核内用 Maxs 实现 y=max(x,0)，补齐 tiling 多核与 UB 切分，支持 float16/float32
