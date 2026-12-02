# AddCustom 算子（add_custom）

- 功能：`z = x + y`（逐元素加法）
- 输入/输出：2 维 `[N2, N1]` 张量，数据类型 float16，数据格式 ND
- 实现框架：Ascend C（CANN 8.0 自定义算子工程，msopgen 生成工程模板 + 手写算子实现）

## 目录结构

```
AddCustom
├── add_custom.json          # 算子原型定义（msopgen 输入）
├── op_host
│   ├── add_custom_tiling.h  # Tiling 数据结构定义
│   └── add_custom.cpp       # 算子原型注册、Shape/类型推导、Tiling 实现
├── op_kernel
│   └── add_custom.cpp       # Ascend C 核函数实现
├── config
│   └── AddCustom_case.json  # ST 测试用例（[8,2048] fp16 ND）
└── README.md
```

> 注意：CANN 工具链仅支持 Linux。以下命令请在已安装 CANN 8.0 开发套件（toolkit）
> 且有昇腾 AI 处理器的 Linux 服务器上执行（物理机或昇腾容器均可）。

## 一、编译

### 1. 配置 CANN 环境变量

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 替换为实际 CANN 安装路径
```

### 2. 生成算子工程

```bash
mkdir -p $HOME/sample
cp add_custom.json $HOME/sample/

${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen gen \
    -i $HOME/sample/add_custom.json \
    -c ai_core-Ascend910B3 \
    -lan cpp \
    -out $HOME/sample/AddCustom
```

- `-c` 参数中的 soc_version 用 `npu-smi info` 查询：取 "Name" 字段值，前面加 `Ascend`。
  例如 Name 为 910B3 → `Ascend910B3`；310P3 → `Ascend310P3`。
  同系列型号创建的工程基础功能通用。

### 3. 覆盖手写实现文件

将本目录下 3 个实现文件覆盖到 msopgen 生成的工程对应目录（模板文件仅骨架，用实际实现替换）：

```bash
cp op_host/add_custom_tiling.h  $HOME/sample/AddCustom/op_host/
cp op_host/add_custom.cpp       $HOME/sample/AddCustom/op_host/
cp op_kernel/add_custom.cpp     $HOME/sample/AddCustom/op_kernel/
```

### 4. 配置编译路径并编译

修改 `$HOME/sample/AddCustom/CMakePresets.json` 中 `ASCEND_CANN_PACKAGE_PATH`
的 value 为 CANN 软件包安装路径（例如 `/usr/local/Ascend/ascend-toolkit/latest`）。

```bash
cd $HOME/sample/AddCustom
./build.sh
```

编译成功后生成 `build_out/custom_opp_<os>_<arch>.run`，
例如 `build_out/custom_opp_ubuntu_x86_64.run`。

> build.sh 内部通过 CMake 调用毕昇（bisheng）编译器完成编译：
> host 侧（tiling/注册）编译为 liboptiling.so，kernel 侧编译为二进制 kernel
> （等价底层命令形如 `bisheng add_custom.cpp --npu-arch=dav-2201`，
> 910B 系列 npu-arch 为 dav-2201，其余型号见 CANN 文档对应表）。

## 二、部署算子包

```bash
cd $HOME/sample/AddCustom/build_out
./custom_opp_ubuntu_x86_64.run
# 或指定安装路径：
# ./custom_opp_ubuntu_x86_64.run --install-path=<path>
```

安装后算子部署到 OPP 算子库 `vendors/customize` 目录。使用前执行：

```bash
source <安装路径>/vendors/customize/bin/set_env.bash
# （该脚本会把安装路径追加到环境变量 ASCEND_CUSTOM_OPP_PATH）
```

## 三、ST 验证（可选）

```bash
mkdir -p $HOME/AddCustom_st
cp config/AddCustom_case.json $HOME/AddCustom_st/

export DDK_PATH=$HOME/Ascend/ascend-toolkit/latest      # 替换为实际安装路径
export NPU_HOST_LIB=$DDK_PATH/runtime/lib64/stub

cd $DDK_PATH/python/site-packages/bin
./msopst run -i $HOME/AddCustom_st/AddCustom_case.json -soc Ascend910B3 -out $HOME/AddCustom_st
```

预期输出 `success count: 1`，详细结果见 `st_report.json`。

## 四、适配说明

1. **芯片型号**：`op_host/add_custom.cpp` 中 `this->AICore().AddConfig("ascend910b")`
   按实际芯片修改；910A/910B 为 `ascend910b`，310P 为 `ascend310p`，可多次调用 AddConfig 支持多型号。
2. **CANN 版本差异**：`UnknownShapeFormat(...)` 在 8.0.0/8.0.RC1 官方样例中存在；
   若所用 CANN 版本编译报错（API 已移除），删除相应 3 行即可。
3. **调用方式**：部署后可通过 aclnn 二段式接口调用
   `aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`，
   或经图引擎/框架（PyTorch NPU 等）以算子名 `AddCustom` 调用。
