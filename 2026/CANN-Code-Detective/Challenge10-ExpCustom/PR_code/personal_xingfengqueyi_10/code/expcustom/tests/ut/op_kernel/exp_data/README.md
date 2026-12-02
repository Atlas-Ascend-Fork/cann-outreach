# exp kernel UT 测试数据说明

kernel UT（`test_exp.cpp`）的输入数据与输出比对均复用 `samples/` 目录：

1. `bash tests/ut/run.sh` 会先执行 `python3 samples/sample.py generate --directory samples/build-cpu`，
   生成 `samples/build-cpu/input/x.bin` 与 golden 数据 `samples/build-cpu/golden/y.bin`。
2. kernel UT 从环境变量 `SAMPLE_DIR` 指向的目录读取输入，运行核函数后写出 `output/y.bin`。
3. `python3 samples/sample.py verify --directory $SAMPLE_DIR` 将 `output/y.bin` 与 `golden/y.bin` 精度比对。

本目录无需手工放置 bin 文件。

注意：样例输入数据范围为 `[-3, 3]`。自然指数 `e^x` 随 `x` 指数增长，大输入会在
float16 下溢出为 `inf`（fp16 最大约 65504）、在 float32 下损失有效精度，因此样例
数据必须取小范围（`e^3 ≈ 20.09`，float16 / float32 均可精确表示）。
