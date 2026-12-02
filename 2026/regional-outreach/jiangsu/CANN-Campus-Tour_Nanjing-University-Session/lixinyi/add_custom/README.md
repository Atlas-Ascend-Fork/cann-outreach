# add_custom 算子工程

基于 Ascend C 编程语言实现的逐元素加法自定义算子。

## 一、算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式：

```
z = x + y
```

| 属性 | 值 |
| ---- | ---- |
| 算子名称 | `add_custom` |
| 输入 | `x`：float16 张量；`y`：float16 张量 |
| 输出 | `z`：float16 张量，`z = x + y` |
| Shape | 二维 `[N2, N1]`，`x`/`y`/`z` shape 一致 |
| 数据类型 | float16 |
| 数据格式 | ND |
| 支持平台 | 昇腾 AI 处理器（Atlas 系列），AI Core（向量） |

## 二、工程结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、Shape 推导、Tiling 计算
│   └── add_custom_tiling.h   # Host/Kernel 共用的 Tiling 数据结构
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   └── add_custom.cpp        # AI Core 核函数 add_custom
├── scripts/                  # 辅助脚本
│   ├── gen_data.py           # 生成输入数据与 golden 数据
│   └── verify_result.py      # 校验算子输出与 golden 一致性
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 三、适用环境

- 硬件：Atlas 推理系列产品 / Atlas 200/300/500 训练产品、Atlas A2 等支持 Ascend C 的昇腾 AI 处理器
- 软件：CANN Toolkit（ascend-toolkit）>= 7.0，已配置环境变量 `ASCEND_HOME_PATH`
- 系统：Linux（aarch64/x86_64），Python 3.x（numpy，用于脚本）
- 编译器：CMake >= 3.16，GCC 支持 C++17

## 四、编译命令

在工程根目录执行：

```bash
# 默认 CANN 安装路径 /usr/local/Ascend/ascend-toolkit/latest
./build.sh

# 或显式指定 CANN 安装路径
./build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建产物为 Host 侧算子库（`libadd_custom.so`），生成于 `build/` 目录。

## 五、验证方法

以 `N2=8, N1=16` 为例：

1. **生成测试数据**（脚本位于 `scripts/`）：

   ```bash
   cd scripts
   python3 gen_data.py 8 16
   # 生成 input_x_8_16.bin / input_y_8_16.bin / golden_8_16.bin
   ```

2. **编译运行 Kernel**：将本工程导入 CANN 算子开发/调试工程（如基于 `msopst` 或 `Ascend C` 单算子调用工程），以 `input_x_8_16.bin`、`input_y_8_16.bin` 作为输入运行核函数，将输出保存为 `output_z_8_16.bin`。

3. **校验精度**：

   ```bash
   cd scripts
   python3 verify_result.py 8 16 [output_z_8_16.bin 的路径]
   # 输出 [PASS] 表示算子结果与 golden 一致
   ```

## 六、说明

- 本工程按要求只包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项，不含任何 Git 元数据、缓存或编译产物。
- Tiling 策略采用 simple 模式：`tileNum = 1`，单 AI Core 一次完成全部 `[N2, N1]` 元素的计算；Kernel 内部使用 double buffer（`BUFFER_NUM = 2`）提升搬运与计算并行度。
