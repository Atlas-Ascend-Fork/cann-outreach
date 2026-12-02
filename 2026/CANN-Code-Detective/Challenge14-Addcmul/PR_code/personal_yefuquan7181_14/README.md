# Challenge 14 · Addcmul（个人信息）

- 贡献者：yefuquan7181
- 代码目录：`code/exercises/`
- 平台验证：CANNJudge 第14期，提交 ID `1415019`，状态 **PASS**（2/2 测试点，2026-11-19）

## 实现说明

算子语义：`y = input + value * x1 * x2`，`value` 为标量属性（默认 1.0）。

### Tiling（op_host）

- 读取输入 dtype 与属性 `value`，按 `ascend910b` 的核数做多核切分：`blockDim = min(coreNum, CeilDiv(totalNum, 1024))`，每核 `blockFactor` 向上对齐到 8 元素。
- UB 分块按每元素占用字节数估算（3 路输入双缓冲 + 1 路输出双缓冲 + float32 计算临时缓冲），向下取整到 8 元素对齐，并封顶不超过 `blockFactor`。
- workspace 置 0（纯 Elementwise，无需系统 workspace）。
- 通过 tiling key 区分 half / float 两条模板实例。

### Kernel（op_kernel）

- `BUFFER_NUM = 2` 双缓冲；三条 `TQue<VECIN>`（input / x1 / x2）与一条 `TQue<VECOUT>`，外加 `TBuf<VECCALC>` 计算缓冲。
- 尾块按 `min(blockLength, totalNum - offset)` 处理，不越界读写。
- half 路径：Cast 到 float32 完成 `x1*x2*value + input` 后再 Cast 回 half，单次舍入。
- float 路径：原地计算，省一次转换。

## 目录

```
code/exercises/
├── CMakeLists.txt
├── build.sh
├── op_host/        # op_def、infershape、tiling、CMakeLists
├── op_kernel/      # kernel 入口、模板实现、tiling data/key、CMakeLists
├── examples/       # aclnn 调用示例
└── tests/ut/       # 单元测试骨架
```

- 联系邮箱：yefuquan7181@qq.com
