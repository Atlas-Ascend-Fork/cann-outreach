# add_custom

AscendC 逐元素加法算子：z = x + y

- 输入：x、y，shape [N2, N1]，dtype float16
- 输出：z，shape 与输入一致
- tiling：总元素数均分到 32 个 AICore

## 目录结构

```
./CMakeLists.txt
./build.sh
./README.md
op_host/
op_kernel/
scripts/
```

## 编译

```bash
bash build.sh
```
