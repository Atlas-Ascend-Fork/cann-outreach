# add_custom 算子

## 1. 算子功能

`add_custom` 算子使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- **算子名称**：add_custom
- **输入**：`x`、`y`，均为 float16 类型张量，数据格式 ND
- **输出**：`z`，float16 类型张量，数据格式 ND
- **Shape**：2 维 `[N2, N1]`，三个张量 shape 一致
- **实现要点**：Host 侧完成 tiling（按 `tileLength = 2048` 切分循环次数），Kernel 侧采用双缓冲（double buffer）流水并行搬运-计算-搬出

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas 推理/训练系列（Ascend 910 / 910B / 310P） |
| 操作系统 | Linux x86_64 / aarch64 |
| CANN | CANN Toolkit 7.0 及以上版本（含 Ascend C 编译工具链） |
| Python | 3.7 及以上（验证脚本使用，需安装 numpy） |

环境变量：安装 CANN 后需 source 环境脚本：

```bash
source ${ASCEND_HOME}/ascend-toolkit/setenv.bash   # ASCEND_HOME 默认为 /usr/local/Ascend
```

## 3. 工程目录结构

```
add_custom/
├── op_host/                          # Host 侧实现
│   ├── add_custom.cpp                # 算子原型定义（输入/输出/属性注册）
│   ├── add_custom_tiling.h           # TilingData 结构定义
│   └── add_custom_tiling.cpp         # Tiling 计算实现
├── op_kernel/
│   └── add_custom.cpp                # Kernel 侧 Ascend C 实现
├── scripts/
│   ├── verify_add_custom.py          # 结果对拍验证脚本
│   └── deploy_and_verify.sh          # 部署检查与快速验证入口
├── build.sh                          # 构建入口
├── CMakeLists.txt                    # 构建配置
└── README.md
```

## 4. 编译命令

```bash
cd add_custom
chmod +x build.sh
./build.sh
```

如 CANN 未安装在默认路径，请显式指定：

```bash
ASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest ./build.sh
```

构建产物位于 `build/` 目录下（算子库 `lib*.so` 及算子安装包 `*.zip`）。

## 5. 验证方法

### 5.1 部署算子

将构建得到的自定义算子包安装到 CANN 环境（或设置 `ASCEND_CUSTOM_OPP_PATH` 指向构建产物目录）：

```bash
# 方式一：安装算子包
${ASCEND_HOME}/ascend-toolkit/latest/bin/package -i build/*.zip

# 方式二：设置自定义算子路径
export ASCEND_CUSTOM_OPP_PATH=/path/to/add_custom/build_out
```

### 5.2 结果对拍验证

```bash
python3 scripts/verify_add_custom.py --n2 8 --n1 8192 --device 0
```

脚本会生成随机 float16 输入，调用算子计算 `z = x + y`，并与 numpy 参考结果对拍（容差 `rtol=1e-3, atol=1e-3`），输出 `[PASS]` 或 `[FAIL]`。

也可使用一键脚本：

```bash
./scripts/deploy_and_verify.sh
```

### 5.3 预期输出

```
[PASS] 结果对拍通过 (max diff = 0.000000)
```

## 6. 常见问题

1. **CANN 包路径找不到**：确认 `ASCEND_CANN_PACKAGE_PATH` 指向有效的 toolkit 安装目录。
2. **验证脚本报 `NotImplementedError`**：`scripts/verify_add_custom.py` 中 `execute_add_custom` 需根据实际部署方式替换为 `aclnnAddCustom` 调用或使用 AclNNInvocation 工程调用，详见脚本内注释。
3. **支持型号**：算子原型默认注册了 ascend910 / ascend310p / ascend910b，其他型号请在 `op_host/add_custom.cpp` 中追加对应的 `AddConfig`。
