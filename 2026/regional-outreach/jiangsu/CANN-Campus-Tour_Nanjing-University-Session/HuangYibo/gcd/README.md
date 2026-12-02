# gcd123 算子

基于 Ascend C（CANN）开发的逐元素最大公约数（GCD）自定义算子，支持 4 维 Broadcast。

## 算子说明

| 项 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 功能 | 逐元素求最大公约数：`out = gcd(self, other)` |
| 输入 | `self`（float16, ND）、`other`（float16, ND） |
| 输出 | `out`（float16, ND） |
| Shape | 4 维 `[N4, N3, N2, N1]`；两输入须满足 Broadcast 关系，输出 shape 为 Broadcast 结果 |
| 数据类型 | float16 |
| 数据格式 | ND |
| 构建目标 | 昇腾 910B（A2 系列，`ascend910b`），可改其他目标 |

### 计算语义

- `self` / `other` 逐元素四舍五入（远离零方向）为最接近的整数后，按欧几里得算法求 GCD；
- 负数先取绝对值；`gcd(0, x) = x`，`gcd(0, 0) = 0`；
- float16 可表示值求得的 GCD 仍能被 float16 精确表示，写回无精度损失。

## 工程结构

```
.
├── CMakeLists.txt              # 顶层：npu_op_package（RUN 包），构建目标配置
├── op_host/
│   ├── CMakeLists.txt          # npu_op_code_gen + tiling/aclnn 动态库
│   └── gcd123.cpp              # 算子原型注册、Broadcast Shape 推导、Tiling
└── op_kernel/
    ├── CMakeLists.txt          # npu_op_kernel_sources/library
    ├── gcd123.cpp              # 核函数：4D Broadcast 展开 + GCD 计算
    ├── gcd123_tiling.h         # 共享 TilingData（host/kernel 共用）
    └── tiling_key_gcd123.h     # TilingKey 模板选择（float16）
```

## 编译

需要 CANN 9.0.0 环境（Hidevlab / NoteBook 在线环境，或装有 Atlas 910B 的服务器）：

```bash
source /usr/local/Ascend/cann/set_env.sh   # 按实际 CANN 安装路径调整
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译产物输出在 `build/` 目录，包含 `.run` 格式算子安装包。

## 部署

```bash
./build/custom_opp_*.run
```

安装完成后算子位于 `$ASCEND_OPP_PATH/vendors/custom/`（op_api / op_impl / scripts / version.info）。

## 验证

可通过单算子 API 调用：`aclnngcd123GetWorkspaceSize` / `aclnngcd123`（头文件 `aclnn_gcd123.h`，链接 `cust_opapi`）。示例用例：

| 张量 | shape | 说明 |
| --- | --- | --- |
| self | `[2, 2, 1, 4]` | 第3维为 1，参与广播 |
| other | `[1, 1, 3, 4]` | 第1/2维为 1，参与广播 |
| out | `[2, 2, 3, 4]` | Broadcast 结果，逐元素 GCD |

## 注意事项

- `op_host/gcd123.cpp` 中 `AddConfig("ascend910b")` 必须与顶层 `CMakeLists.txt` 的 `ASCEND_COMPUTE_UNIT` 一致；更换构建目标时两处同步修改。
- `op_kernel/gcd123.cpp` 的文件名按 OpType 转换规则（`gcd123` → `gcd123.cpp`）自动匹配；如重命名核函数文件，需在 `op_kernel/CMakeLists.txt` 的 `npu_op_kernel_sources` 中显式指定 `OP_TYPE` 与 `KERNEL_FILE`。
- 核函数按 8 核切分（`SetBlockDim(8)`），任意核数下均可正确工作（余数分给前若干核）。
