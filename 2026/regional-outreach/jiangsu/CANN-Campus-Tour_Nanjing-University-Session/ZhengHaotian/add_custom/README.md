# add_custom 自定义算子（Ascend C / MindSpore）

对两个输入张量执行逐元素加法的昇腾自定义算子，基于 **Ascend C（AOT 类型）** 开发，通过 `ops.Custom(func_type="aot")` 接入 MindSpore。

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 / 输出 | 输入 `x`、`y`（均为张量），输出 `z`（张量） |
| Shape 形状 | 2 维，如 `[N2, N1]`（输出与 `x` 相同） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 2. 目录结构

```
add_custom/
├── add_custom.json            # 算子原型定义（msopgen 输入 / 规格说明）
├── op_host/
│   ├── add_custom.cpp         # Host 侧：算子注册 + InferShape + TilingFunc
│   └── add_custom_tiling.h    # Tiling 数据定义（totalLength / tileNum）
├── op_kernel/
│   └── add_custom.cpp         # Kernel 侧：Ascend C 核函数（z = x + y）
├── st/
│   └── add_custom_case.json   # ST 测试用例（msopst 输入）
├── python/
│   └── custom_add_custom.py   # MindSpore 使用示例（ops.Custom）
└── README.md
```

> 编译脚手架（`CMakeLists.txt`、`cmake/`、`build.sh`、`CMakePresets.json`、`framework/`、`scripts/`）由 `msopgen` 按你的 CANN 版本自动生成，见「4. 构建」。

## 3. 环境准备

- 已安装 CANN，记其安装路径为 `${CANN_INSTALL_PATH}`（例如 `/usr/local/Ascend/latest`）。
- 通过 `npu-smi info` 查询昇腾 AI 处理器型号（soc），例如 `ascend910b`、`ascend310p`。

## 4. 构建

1. 用 `msopgen` 根据原型文件生成算子工程脚手架（含 CMake 构建系统）：

   ```bash
   ${CANN_INSTALL_PATH}/python/site-packages/bin/msopgen gen \
       -i add_custom/add_custom.json \
       -c ai_core-<soc> \
       -lan cpp \
       -out add_custom
   ```

   `<soc>` 替换为实际型号，如 `ai_core-ascend910b`。生成后 `add_custom/` 下会包含
   `build.sh`、`CMakeLists.txt`、`cmake/`、`CMakePresets.json` 等。
   （本仓库已提供 `op_host/`、`op_kernel/` 的实现，生成脚手架后请确保这两个目录中的
   文件与仓库一致——即覆盖 msopgen 生成的模板核函数/Host 文件。）

2. 修改 `add_custom/CMakePresets.json`，把 `ASCEND_CANN_PACKAGE_PATH` 指向 CANN 安装路径：

   ```json
   "ASCEND_CANN_PACKAGE_PATH": {
       "type": "PATH",
       "value": "/usr/local/Ascend/latest"
   }
   ```

3. 编译，生成算子安装包：

   ```bash
   cd add_custom
   ./build.sh
   ```

   成功后在 `build_out/` 下生成 `custom_opp_<os>_<arch>.run`（如 `custom_opp_ubuntu_x86_64.run`）。

## 5. 部署

```bash
./build_out/custom_opp_<os>_<arch>.run
# 或指定安装目录：
./build_out/custom_opp_<os>_<arch>.run --install-path=<path>
```

部署后算子文件进入 OPP 算子库 `vendors/customize` 目录。若用 `--install-path` 指定了目录，
使用前需执行 `source <path>/vendors/<vendor>/bin/set_env.bash`，把路径加入 `ASCEND_CUSTOM_OPP_PATH`。

## 6. ST 测试（msopst）

```bash
export DDK_PATH=${CANN_INSTALL_PATH}
export NPU_HOST_LIB=${CANN_INSTALL_PATH}/runtime/lib64/stub
cd ${CANN_INSTALL_PATH}/python/site-packages/bin
./msopst run -i add_custom/st/add_custom_case.json -soc <soc> -out <out_dir>
```

成功时输出 `success count: 1 / failed count: 0`，详细结果见生成的 `st_report.json`。

## 7. 在 MindSpore 中使用

参考 `python/custom_add_custom.py`：

```python
import numpy as np
import mindspore as ms
import mindspore.ops as ops

ms.set_context(device_target="Ascend")

custom_add = ops.Custom(
    func="add_custom",
    out_shape=lambda x, _y: x,   # 输出 shape = 输入 x 的 shape
    out_dtype=lambda x, _y: x,   # 输出 dtype = 输入 x 的 dtype
    func_type="aot",
)

x = ms.Tensor(np.random.uniform(0.1, 1.0, (8, 2048)).astype(np.float16))
y = ms.Tensor(np.random.uniform(0.1, 1.0, (8, 2048)).astype(np.float16))
z = custom_add(x, y)
```

## 8. 说明与限制

- 实现基于 Ascend C 官方向量加样例：三级流水「搬入 → 计算 → 搬出」，双 buffer。
- Tiling 按 `totalLength / BLOCK_DIM / TILE_NUM / BUFFER_NUM` 整除切分（默认
  `BLOCK_DIM=8`、`TILE_NUM=8`、`BUFFER_NUM=2`）。当 `N2*N1` 不能被 `8*8*2=128` 整除时，
  尾部不足一块的数据不会被处理。生产环境如需支持任意 shape，请在 `TilingFunc` / 核函数中补充尾部处理。
- Host 侧 `AddConfig(...)` 注册的昇腾型号请按实际硬件替换（`npu-smi info` 查询）。
- 算子注册名与 kernel 函数名均为 `add_custom`；`ops.Custom(func="add_custom")` 中的
  `func` 必须与之一致。
- 仅支持 `float16` / `ND`（与需求一致）；如需扩展数据类型或格式，在原型 JSON 与 Host 注册的
  `DataType` / `Format` 中同步增加。
