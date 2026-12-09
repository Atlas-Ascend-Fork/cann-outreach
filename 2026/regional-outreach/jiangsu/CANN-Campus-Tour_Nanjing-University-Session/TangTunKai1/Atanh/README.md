# atanh 自定义算子（AscendC）

基于 AscendC 框架实现的逐元素反双曲正切 atanh 自定义算子，采用 CANN 工程化算子开发流程（`npu_op_*` CMake 接口）。编译产物为 `.run` 算子安装包，部署后可通过 aclnn 单算子 API 调用。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | atanh（注册算子类型名为 `Atanh`，遵循 CANN 大驼峰命名习惯；核函数入口函数名为 `atanh`） |
| 输入 | `x`，1 个输入 |
| 输出 | `y`，1 个输出，`y = atanh(x)` |
| Shape | 4 维 `[N4, N3, N2, N1]`（逐元素计算） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 构建目标 | ascend910b（Atlas A2 系列，可更换，见 §8） |

> **值域说明**：AscendC `Atanh` 高阶接口要求输入位于 `(-0.99, -0.001) ∪ (0.001, 0.99)` 区间内，超出该值域的输出结果无效（数学上 atanh 仅在 (-1, 1) 有定义，x=±1 时为 ±∞，|x|>1 时为 NaN）。

## 2. 工程结构

```
Atanh
├── CMakeLists.txt              # 工程 CMakeLists（声明算子包、构建目标）
├── CMakePresets.json           # CMake Presets（供 IDE，如 CLion 使用）
├── build.sh                    # 一键构建脚本（Linux + CANN 环境）
├── op_host
│   ├── atanh.cpp               # 算子原型注册（OpDef）、Shape/数据类型推导、Tiling 实现
│   └── CMakeLists.txt          # Host 侧构建（aclnn API 库 + Tiling 库）
├── op_kernel
│   ├── atanh.cpp               # 核函数（Kernel）侧实现（TPipe/TQue 双缓冲 + AscendC::Atanh）
│   ├── atanh_tiling.h          # TilingData 结构体定义（Host 与 Kernel 共享）
│   └── CMakeLists.txt          # Kernel 侧构建
└── test
    └── atanh_aclnn_test.cpp    # aclnn 端到端测试（不参与算子包构建）
```

## 3. 实现要点

### 3.1 Host 侧 Tiling（op_host/atanh.cpp）

- 总元素数 = 输入 Shape 各维之积，向上对齐到 32B（16 元素），满足 MTE 搬运对齐要求；
- **多核切分**：每个核处理 `blockLength` 个元素，最后一个核承接余数 `lastCoreExtraLen`，避免整数除法静默丢失尾部数据；
- **核内分块**：主块每块 `tileLength` 个元素，尾块由 Kernel 侧按 `coreLen % tileLength` 计算（16 元素对齐，可直接用 `DataCopy` 搬运）；
- **tile 长度选择**：按 UB 空间约束（双缓冲数据 + Atanh 临时空间 ≤ UB）从 32KB 开始逐次减半选取；
- **临时空间**：`AscendC::GetAtanhMaxMinTmpSize` 在 Host 侧获取单块计算所需临时空间范围，选定大小经 `tmpBufferSize` 传入 Kernel 侧。

### 3.2 Kernel 侧（op_kernel/atanh.cpp）

- `TPipe`/`TQue` 双缓冲（输入/输出队列各 2 块），MTE2 搬入与 MTE3 搬出同 Vector 计算并行；
- 核心计算：`AscendC::Atanh(yLocal, xLocal, tmpLocal, len)`，临时空间在 `tmpQue`（VECCALC）队列中分配；
- **尾块处理**：所有搬运长度（主块、尾块、每核数据长度）均为 16 元素（32B）对齐，规避 `DataCopy` 向下取整丢元素与越界访问问题。

## 4. 构建环境要求

- 已安装 CANN 的 Linux 环境（本工程依据 CANN 8.5.0 文档开发，建议 CANN 8.3.0 及以上）；
- ascend910b 系列（Atlas A2）目标设备（编译与运行）；
- cmake ≥ 3.19、g++。

## 5. 编译

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd Atanh
./build.sh                 # 默认目标芯片 ascend910b
# 或指定其他芯片：
./build.sh ascend310p
```

编译产物：`build/custom_opp_*.run`（算子安装包）。

## 6. 部署

```bash
cd Atanh
./build/custom_opp_*.run
# 安装完成后算子包位于 $ASCEND_OPP_PATH/vendors/customize/，设置单算子 API 库路径：
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
```

## 7. 测试

```bash
cd Atanh/test
g++ -std=c++14 -o atanh_aclnn_test atanh_aclnn_test.cpp \
    -I"${ASCEND_HOME_PATH}/include" \
    -I"${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/include" \
    -L"${ASCEND_HOME_PATH}/lib64" \
    -L"${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib" \
    -lacl_runtime -lcust_opapi \
    -Wl,-rpath,"${ASCEND_HOME_PATH}/lib64" \
    -Wl,-rpath,"${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib"
./atanh_aclnn_test
```

测试内容：4 维 Shape 2x4x3x2 的 float16 ND 张量，在设备上执行算子，与 Host 侧 `std::atanh` 逐元素比对（容差 2e-2）。若生成的单算子头文件名与 `opapi/aclnn_atanh.h` 不一致，以部署目录 `op_api/include/opapi/` 下实际文件名为准。

## 8. 更换构建目标芯片

1. `op_host/atanh.cpp`：修改 `AddConfig("ascend910b")` 参数为实际芯片；
2. `build.sh` / `CMakeLists.txt`：修改 `ASCEND_SOC_SERIES` 取值（或 `./build.sh <芯片名>` 传参）；
3. `CMakePresets.json`：如使用 Presets，同步修改。

## 9. 说明

- 注册的算子类型名为 `Atanh`（CANN 命名习惯为大驼峰，核函数入口函数名为 `atanh`）。若需与内置 Atanh 算子区分，或测试框架要求特定名称，可重命名算子类（如 `AtanhCustom`），同时需保持 `op_kernel/CMakeLists.txt` 中 `OP_TYPE` 与核函数入口函数名一致；
- `test/` 目录不参与算子包构建（未通过 CMake `add_subdirectory` 加入）；
- 若所用 CANN 版本不提供 `AscendC::Atanh` 高阶接口，可用 `Add`/`Sub`/`Div` 与 `Log` 高阶接口手工实现：`atanh(x) = 0.5 * ln((1+x)/(1-x))`。
