# challenge11_sqrtcustom

提交团队: 独立研究者
提交者: yefuquan7181


## 算子实现介绍

多核 + UB 分块实现：blockDim=min(coreNum, CeilDiv(totalNum,1024))，blockFactor=CeilDiv(totalNum,blockDim)；UB 每块按 32B 对齐，双缓冲 + DataCopyPad，尾块按精确字节数搬运。float32 直接调用 AscendC::Sqrt；float16 先升 float32 开方再回写 half，只舍入一次。空 tensor 下发零长度 tiling，kernel 空转。
