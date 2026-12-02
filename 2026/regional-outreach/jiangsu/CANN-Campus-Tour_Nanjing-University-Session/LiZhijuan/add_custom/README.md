# AddCustom 算子

基于 **Ascend C** 实现的自定义逐元素加法算子。

## 算子定义

- 算子名称：`add_custom`
- 功能：对两个输入张量 x, y 执行逐元素加法，返回结果张量 z（z = x + y）
- shape：2 维，如 [N2, N1]（任意 2 维 shape 均支持）
- 数据类型：float16
- 数据格式：ND

## 目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        #   算子原型注册、shape 推导、Tiling 实现
│   └── add_custom_tiling.h   #   TilingData 定义（与 Kernel 侧共用）
├── op_kernel/
│   └── add_custom.cpp        # Kernel 侧：核函数实现（CopyIn -> Compute -> CopyOut 流水）
├── scripts/
│   ├── gen_data.py           # 生成验证输入数据与真值
│   └── verify_result.py      # 比对算子输出与真值
├── build.sh                  # 一键编译脚本
├── CMakeLists.txt            # 编译配置（Host: g++ / Kernel: bisheng）
└── README.md
```

## 编译

在装有 CANN Toolkit 8.1+ 的昇腾开发环境（Linux）执行：

```bash
bash build.sh                # 默认 dav-2201（Atlas A2/910B）
bash build.sh dav-xxxx      # 按实际芯片型号指定 NPU 架构版本
```

产物：

- `build/libadd_custom.so` —— Host 侧算子库
- `build/add_custom_kernel.o` —— Kernel 侧目标文件

单独编译 Kernel（bisheng 直调）：

```bash
bisheng -x asc op_kernel/add_custom.cpp -I op_host \
        -o add_custom --npu-arch=dav-2201
```

## 实现说明

1. ND 格式下 2 维张量内存按行连续，Kernel 将 [N2, N1] 扁平化为 `N2*N1` 个 float16 元素处理，通过 TilingData 传入总长度，支持任意 2 维 shape；
2. 多核并行：Host Tiling 按数据量自动选择 1~8 个核，Kernel 内用乘除法精确切分区间，处理余数不重不漏；
3. 核内采用「分块 + 双缓冲（double buffer）」流水：CopyIn（GM→UB）→ Add 矢量计算 → CopyOut（UB→GM）。

## 注意事项

- `op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")` 需按实际设备型号修改；
- 编译命令需在昇腾环境执行（本仓库在 Windows 上仅维护代码，无法本地编译验证）。
