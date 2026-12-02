# addcmul kernel UT 测试数据说明

kernel UT（`test_addcmul.cpp`）的输入数据与输出比对均复用 `samples/` 目录：

1. `bash tests/ut/run.sh` 会先执行 `python3 samples/sample.py generate --directory samples/build-cpu`，
   生成 `samples/build-cpu/input/{input.bin, x1.bin, x2.bin}` 与 golden 数据 `samples/build-cpu/golden/y.bin`。
2. kernel UT 从环境变量 `SAMPLE_DIR` 指向的目录读取三路输入，运行核函数后写出 `output/y.bin`。
3. `python3 samples/sample.py verify --directory $SAMPLE_DIR` 将 `output/y.bin` 与 `golden/y.bin` 精度比对。

本目录无需手工放置 bin 文件。
