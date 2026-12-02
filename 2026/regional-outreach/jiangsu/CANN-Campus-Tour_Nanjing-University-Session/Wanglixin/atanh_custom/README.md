# atanh 算子

对输入张量 `x` 逐元素计算反双曲正切，返回结果张量 `z`。

- **算子名称**：atanh
- **数学公式**：z = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
- **Shape**：4 维 `[N4, N3, N2, N1]`
- **数据类型**：float16
- **数据格式**：ND
- **开发框架**：Ascend C

## 目录结构

```
atanh/
├── op_host/                 # host 侧：算子定义、tiling、shape 推导
│   ├── atanh_def.cpp
│   ├── atanh.cpp
│   └── atanh_tiling.h
├── op_kernel/               # device 侧：Ascend C 核函数
│   └── atanh.cpp
├── scripts/                 # 辅助脚本
│   └── gen_data.py
├── test/                    # 测试验证
│   └── atanh_test.py
├── build.sh                 # 编译入口
├── CMakeLists.txt           # 构建配置
├── design.md                # 设计文档
└── README.md
```

## 编译

前置条件：已安装 CANN Toolkit 并 source 环境变量（`setenv.sh` / `ascendecho`）。

```bash
./build.sh <soc_version>          # 如 Ascend910B1，默认 Ascend910B1
```

或使用 CMake：

```bash
mkdir -p build && cd build
cmake .. -DASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
make && make install
```

编译产物部署到自定义算子目录：

```bash
cp -r build_out/custom_opp_* $ASCEND_HOME_PATH/opp/vendors/
```

## 验证

```bash
python test/atanh_test.py
```

脚本生成 `[2, 3, 4, 16]` 的 float16 随机张量（裁剪到 (-0.99, 0.99)），调用 atanh 并
与 PyTorch 的 `torch.atanh(x)` 比对（rtol=atol=1e-3）。

## 辅助脚本

```bash
python scripts/gen_data.py        # 生成测试输入数据 data/x.bin
```
