# add_custom 算子（Ascend C）

逐元素加法算子 `add_custom`：z = x + y。基于昇腾 Ascend C 官方样例
add_custom（CANN asc-tools 仓库）适配而来。

| 项 | 规格 |
|---|---|
| 算子名称 | add_custom |
| 功能 | z = x + y（逐元素加法） |
| shape | 2 维 [N2, N1] |
| 数据类型 | float16（`__half` / `np.float16`） |
| 数据格式 | ND（行主序连续存储） |
| 实现框架 | Ascend C |

## 目录结构

```
add_custom/
├── CMakeLists.txt             CMake 构建配置（直调可执行文件）
├── run.sh                     一键脚本：编译 -> 生成数据 -> 运行 -> 精度验证
├── op_kernel/
│   ├── add_custom_tiling.h    Tiling 常量 + 数据结构（host/kernel 共用）
│   └── add_custom_kernel.asc  核函数实现（KernelAddCustom 类 + add_custom_kernel 入口）
├── op_host/
│   ├── add_custom.asc         Host 侧入口（acl 初始化、Tiling 计算、kernel 启动）
│   └── data_utils.h           测试数据 .bin 读写工具
└── scripts/
    ├── gen_data.py            生成输入 x/y 与 golden（float16，2D [N2, N1]，ND）
    ├── golden.py              golden 参考实现（x + y）
    └── verify_result.py       精度验证（rtol=1e-3, atol=1e-3）
```

## 实现要点

- **ND 格式**：行主序连续存储，2 维 [N2, N1] 展平后总元素数 = N2 * N1，
  逐元素加法按一维切分处理即可。
- **Tiling**：host 侧按 `TILE_LENGTH`（8192 个元素 = 16KB）切 tile，
  平均分给各 AI Core，最后一个 Core 兜底余量（`tailNumLastCore`）。
- **kernel**：每个 AI Core 循环处理自己的 tile：
  `GM -> UB（DataCopyPad）-> Vector Add -> UB -> GM（DataCopyPad）`，
  x/y/z 三个队列双缓冲（3 x 2 x 16KB = 96KB，小于 192KB UB 容量）。
- **尾部对齐**：最后一个 tile 的元素数可能不是 32B（16 个 fp16 元素）的整数倍，
  使用 `DataCopyPad` 支持非对齐尾数。

## 编译（Linux + CANN）

```bash
# 1. 配置 CANN 环境（以实际安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

# 2. 编译
cd add_custom
mkdir -p build && cd build
cmake ..
make -j

# 3. 生成测试数据
python3 ../scripts/gen_data.py

# 4. 运行 kernel
./add_custom

# 5. 精度验证
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

或一键执行：

```bash
cd add_custom
bash run.sh
```

> 目标芯片不是 Ascend 910B（Atlas A2）时，请修改 `CMakeLists.txt` 中的
> `--npu-arch`（如 dav-3510、dav-2101，取值以 CANN 文档为准）。

## 修改 shape

`op_host/add_custom.asc`（main 中 `n2`/`n1`）与 `scripts/gen_data.py`
（`n2, n1`）两处需保持一致。

## 说明

- 本工程为 **kernel 直调** 形态：host 程序直接启动核函数，便于验证算子正确性。
- 如需接入 PyTorch（`torch.ops.npu.add_custom`）或打包成算子 run 包
  （aclnn / 入图），可在本工程基础上参考官方 CANN 文档
  「自定义算子开发」的 aclnn 注册方式与 `npu_op_package` 打包流程扩展。
