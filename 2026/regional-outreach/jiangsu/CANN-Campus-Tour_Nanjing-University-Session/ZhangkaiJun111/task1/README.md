# add_custom 算子

基于 Ascend C 实现的逐元素加法算子：`z = x + y`。

## 算子规格

| 属性 | 值 |
| ---- | -- |
| 算子名称 | add_custom |
| 输入 | x（fp16）、y（fp16） |
| 输出 | z = x + y（fp16） |
| Shape | 2 维 `[N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp        # AI Core kernel 实现（KernelAdd + 核函数 add_custom）
├── op_host/
│   └── add_custom_tiling.h   # host 与 kernel 共享的 TilingData 定义
├── script/
│   ├── gen_data.py           # 生成测试输入数据与 golden 参考数据
│   └── verify_result.py      # 校验算子输出与 golden 的一致性
├── test/
│   ├── main.cpp              # AscendCL host 测试程序
│   └── test_data/
│       └── shape.json        # 测试数据 Shape 描述 [N2, N1] = [4, 8]
├── build.sh                  # 一键构建脚本（-v 编译并运行测试）
└── CMakeLists.txt
```

## 实现说明

- kernel 采用经典的 **CopyIn → Compute → CopyOut** 三段流水。
- 使用 `TQue` 双缓冲（`BUFFER_NUM = 2`）隐藏搬运延迟。
- 数据按一维处理，总元素数 `totalLength = N2 * N1`，按核数切分，每核再按
  `TILE_LENGTH = 2048` 分片循环。
- 核函数入口：

```cpp
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength);
```

## 编译与运行

前提：已安装 CANN Toolkit（`ASCEND_HOME_PATH` 指向安装目录）。

1. 编译 kernel 并生成可执行文件（参考 CANN 样例中的 `cmake` 工具链）：

```bash
cmake -B build -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
cmake --build build
```

2. 生成测试数据：

```bash
python3 script/gen_data.py
```

3. 运行（需 Atlas/AI 处理器环境），并校验结果：

```bash
./build/add_custom
python3 script/verify_result.py
```

程序会生成随机 fp16 数据、在设备上执行 `z = x + y`，并在 host 侧校验结果，
最后输出 `N / N passed`。
