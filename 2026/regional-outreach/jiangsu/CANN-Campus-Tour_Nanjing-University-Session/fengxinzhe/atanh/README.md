# atanh 算子（AscendC）

## 算子说明
- 算子名称：`atanh`
- 输入：1 个（x），float16，ND，4 维形状 `[N4, N3, N2, N1]`
- 输出：1 个（y），float16，ND，形状与输入一致
- 开发框架：AscendC（kernel + host 双侧实现）

## 计算公式
由于 AscendC float16 下直接有 `Atanh` API 的版本不一致，本实现使用基本数学函数组合：

    atanh(x) = 0.5 * (ln(1 + x) - ln(1 - x))

注意：|x| < 1 才有定义（请保证输入合法）。

## 工程结构
```
atanh/
├── op_kernel/atanh.cpp     # device 侧 kernel 实现
├── op_host/atanh.cpp       # host 侧 shape 推导与 tiling
├── op_host/atanh_tiling.h  # tiling 数据结构（host/device 共用）
├── build.h                 # 构建期共享常量（版本、缓存数、tiling 参数）
├── CMakeLists.txt          # 构建脚本
└── README.md
```

## tiling 说明
- `totalLength`：4 维展平后的元素总数 `N4*N3*N2*N1`
- `tileLength`：每次搬运/计算的分片长度（32 元素对齐，最大 128K 元素）
- 当前 `SetBlockDim(1)`，为多核扩展预留接口；kernel 内已按分片 + 尾块实现。

## 编译
需在配置好 CANN 环境的昇腾开发环境执行：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
mkdir -p build && cd build
cmake .. && make
```

随后按 CANN 自定义算子流程（CCE 编译 + 算子包打包）部署到 `op_impl` 目录后即可在模型中调用。
