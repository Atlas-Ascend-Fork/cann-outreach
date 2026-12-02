# add_custom 算子（Ascend C）

## 1. 算子简介

- **算子名称**：add_custom
- **功能**：对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`
- **数学公式**：`z = x + y`
- **Shape**：2 维，如 `[N2, N1]`（内部按一维总长度 totalLength = N2 × N1 切分计算）
- **数据类型**：float16
- **数据格式**：ND

## 2. 文件说明

```
AddCustom/
├── add_custom.json              # 算子原型定义（供 msopgen 生成工程）
├── README.md                    # 本文档
├── op_host/
│   ├── add_custom.cpp           # 算子原型注册、shape 推导、Tiling 实现
│   └── add_custom_tiling.h      # TilingData 定义
└── op_kernel/
    └── add_custom.cpp           # 核函数实现（CopyIn -> Compute -> CopyOut 三级流水）
```

## 3. 生成完整算子工程

本目录提供的是算子的核心实现代码。在装有 CANN 包的 Linux 开发环境中，推荐使用
`msopgen` 工具基于 `add_custom.json` 生成完整工程（含 CMakeLists、build.sh 等），
然后将本目录的三个核心文件覆盖到生成工程的对应位置：

```bash
# 1. 准备 CANN 环境变量
source ${INSTALL_DIR}/set_env.sh

# 2. 由 add_custom.json 生成算子工程（<soc_version> 替换为实际芯片型号，如 Ascend310B1）
${INSTALL_DIR}/python/site-packages/bin/msopgen gen -i ./add_custom.json \
    -c ai_core-<soc_version> -lan cpp -out ./AddCustomProj

# 3. 覆盖三个核心文件
cp op_host/add_custom.cpp        AddCustomProj/op_host/
cp op_host/add_custom_tiling.h   AddCustomProj/op_host/
cp op_kernel/add_custom.cpp      AddCustomProj/op_kernel/
```

> 也可以直接基于官方样例工程
> `samples/operator/ascendc/0_introduction/1_add_frameworklaunch/AddCustom`
> 修改，用本目录的三个文件替换同名文件即可。

## 4. 编译与部署

工程根目录提供 `build.sh` 编译入口脚本，用法：

```bash
# 基本编译（CANN 路径默认取 $ASCEND_HOME_DIR，否则为 /usr/local/Ascend/cann）
./build.sh

# 指定 CANN 路径、处理器型号、并行线程数
./build.sh -c /usr/local/Ascend/cann -v ascend310b1 -j 16

# 编译后直接安装算子包到指定路径
./build.sh -p /usr/local/Ascend/cann/opp/vendors/customize
```

| 选项 | 说明 | 默认值 |
|---|---|---|
| `-c <path>` | CANN 软件包路径 | `$ASCEND_HOME_DIR` 或 `/usr/local/Ascend/cann` |
| `-v <soc>` | AI 处理器型号标识（需与 `AddConfig` 一致） | `ascend310b1` |
| `-j <num>` | 并行编译线程数 | `8` |
| `-p <path>` | 将生成的 .run 算子包安装到指定路径 | 不安装 |

编译成功后，算子安装包 `custom_opp_<os>_<arch>.run` 会生成在 `build_out/` 目录下。
也可不使用脚本，手动执行：

```bash
# 1. 修改 CMakePresets.json 中 ASCEND_CANN_PACKAGE_PATH 为 CANN 包实际安装路径

# 2. 配置并编译（工程根目录执行）
cmake -S . -B build
cmake --build build --target binary package --parallel 8

# 3. 安装算子包
./build_out/custom_opp_ubuntu_x86_64.run
```

> 若使用 `msopgen` 生成的工程模板自带的 `build.sh`，则保留模板脚本即可，
> 本目录提供的 `build.sh` 与其功能等价。

## 5. 注意事项

1. **处理器型号**：`op_host/add_custom.cpp` 中 `this->AICore().AddConfig("ascend310b1")`
   需替换为实际使用的 AI 处理器型号（通过 `npu-smi info` 查询）。
2. **数据对齐**：当前 Tiling 策略要求 totalLength 能被
   `BLOCK_DIM × TILE_NUM × BUFFER_NUM`（默认 8 × 8 × 2 = 128）整除，
   测试时建议使用如 `[8, 2048]`、`[16, 4096]` 等满足条件的 2 维 shape。
3. **GET_TILING_DATA 访问方式**：不同 CANN 版本中该宏展开可能是值或指针，
   若编译报错，将 `tilingData.totalLength` 改为 `tilingData->totalLength`
   （`tileNum` 同理）。
4. **测试验证**：可使用 `msopst` 工具进行 ST 测试，测试用例 shape 示例 `[8, 2048]`，
   dtype `float16`，格式 `ND`。
