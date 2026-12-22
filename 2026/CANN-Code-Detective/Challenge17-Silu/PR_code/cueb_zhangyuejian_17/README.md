# 代码侦探（第17期）· SiLU 算子

参赛单位：首都经济贸易大学密云分校（CUEB）
个人英文标识：ZHANGYUEJIAN_17

## 题目
y = x * sigmoid(x)，输入 x 形状 (8, 2048)，数据类型 float32 / float16，ND 格式，输出同形。

## 实现
Silu 拆成 x / (1 + exp(-x))：先取负、取 exp、加 1，最后做除法。

- fp32：Muls(-1) → Exp → Adds(1) → Div，四条向量指令。
- fp16：先 Cast 升到 fp32 再算，最后 CAST_RINT 舍回 half。
- 切分：16384 个元素按 4 核均分，每核 4096 个，核内不再分块。
- UB 排布：不走 TPipe/TQue 双缓冲，直接在 UB 里静态排 x | y | 三个 fp32 scratch，同步只用硬事件。
- tiling：kernel 入口直接从 GM 读字段，不用 GET_TILING_DATA_WITH_STRUCT。
- tilingKey：schMode 单选模板参数，0 = fp16，1 = fp32。

## 目录
code/silu/ 下分 op_host、op_kernel、examples、tests/ut。

## 编译与测试
cd code/silu
bash build.sh
bash tests/ut/run.sh

## 判题结果
CANNJudge：两用例 Pass，fp32 4.220 us，fp16 4.203 us。