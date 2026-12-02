# add_custom 算子开发工程

基于 Ascend C 编程语言实现的逐元素加法算子。

- **算子名称**：add_custom
- **功能**：z = x + y（逐元素加法）
- **shape**：2 维，如 [N1, N2]
- **数据类型**：float16
- **数据格式**：ND

## 工程目录

```
add_custom/
├── op_host/                  # Host侧代码
│   ├── add_custom.cpp        # 算子注册、shape推导、tiling实现
│   └── add_custom_tiling.h   # tiling结构体定义
├── op_kernel/                # Device侧代码
│   └── add_custom.cpp        # 算子kernel实现（流水并行：CopyIn→Compute→CopyOut）
├── scripts/                  # 辅助脚本
│   ├── gen_data.py           # 生成输入数据与golden数据
│   └── verify_result.py      # 输出与golden精度对比
├── build.sh                  # 一键编译脚本
├── CMakeLists.txt            # 编译配置
└── README.md
```

## 编译

```bash
# 按实际环境调整 CANN 路径与芯片型号
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
export SOC_VERSION=Ascend910B1          # Ascend910B1 / Ascend310B1 等

./build.sh          # 编译产物输出到 build/ 目录
./build.sh -v       # 显示详细编译日志
```

编译产物：

- `build/add_custom_<SOC_VERSION>.o` —— kernel目标文件
- `build/libadd_custom_host.so` —— Host侧算子实现库（shape推导 + tiling）

## 验证

```bash
# 1. 生成输入数据 x、y 与期望输出 golden（float16, ND, [8, 2048]）
python3 scripts/gen_data.py

# 2. 运行算子（通过 msopst / aoe 或自行编写ACL执行程序将 output_0.bin 输出到 data/ 目录）

# 3. 精度对比
python3 scripts/verify_result.py
```

## 实现说明

- kernel 侧使用 8 个 AI Core 并行计算，数据均分，余量分配给前面的 core；每个 core 内部再按 `tileNum` 分块循环，尾部不整除数据单独处理。
- 双向队列 `VECIN`/`VECOUT` + `TPipe` 实现数据搬运与计算流水并行。
- Host 侧 tiling 将元素总数、分块信息写入 `AddCustomTilingData` 传给 kernel。
- shape 推导校验两个输入均为 2 维且 shape 一致，输出 shape/类型/格式与输入相同。
