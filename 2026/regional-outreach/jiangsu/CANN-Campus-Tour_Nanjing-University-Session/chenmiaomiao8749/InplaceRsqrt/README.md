# InplaceRsqrt 算子工程

InplaceRsqrt 是一个 Ascend C 自定义算子：原位计算 `y = 1/sqrt(x)`（x 与 y 同缓冲区时直接覆盖输入张量）。

## 算子说明

| 项目 | 说明 |
|------|------|
| 算子名 | `InplaceRsqrt` |
| Kernel 入口 | `inplace_rsqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)` |
| 输入 | `x`：float16 (half)，ND 格式，4 维 shape [N4, N3, N2, N1] |
| 输出 | `y`：float16 (half)，ND 格式，shape 与 x 相同 |
| 计算 | `AscendC::Rsqrt`（vrsqrt 等效向量指令），批量向量化，无标量循环 |
| 原位语义 | x 与 y 传入同一缓冲区时直接覆盖输入张量 |
| 支持计算单元 | ascend910 / ascend910b / ascend310p / ascend310b |

### 约束

1. 总元素数 `totalNum = N4*N3*N2*N1` 必须是 **128 的整数倍**（即字节数为 256B 倍数），
   满足 DataCopy 的 GM 地址对齐约束；Host 侧 Tiling 已做校验，不满足时返回 `GRAPH_FAILED`。
2. `Rsqrt` 对 half 输入最大误差 1ulp（不满足"双千分之一"误差要求）。
   需要更高精度时，改用 `Sqrt` + `Reciprocal` 两遍向量实现
   （见 `op_kernel/inplace_rsqrt.cpp` 中 `InplaceRsqrtCompute::Exec` 的注释）。
3. 原位调用：通过 aclnn 调用时，输出 `y` 与输入 `x` 传入同一缓冲区即可实现原位覆盖。
   Kernel 保证原位安全：每块 GM 写回发生在该块读取完成之后，且各块区域互不重叠。

## 目录结构

```
InplaceRsqrt
├── build.sh                       // 编译入口脚本（无需修改）
├── CMakeLists.txt                 // 顶层 CMake（无需修改）
├── CMakePresets.json              // 编译配置：ASCEND_COMPUTE_UNIT / CANN 路径（按需修改）
├── cmake/                         // 构建体系脚本（无需修改）
│   ├── config.cmake
│   ├── func.cmake
│   ├── intf.cmake
│   ├── makeself.cmake
│   └── util/                      // 构建辅助脚本
├── framework/                     // AI 框架适配插件（入图场景使用，初学可忽略）
│   └── tf_plugin/
│       └── tensorflow_inplace_rsqrt_plugin.cc
├── op_host                        // Host 侧实现
│   ├── CMakeLists.txt             // 无需修改
│   ├── inplace_rsqrt.cpp          // [算子实现] 原型注册、Shape 推导、Tiling
│   └── inplace_rsqrt_tiling.h     // [算子实现] Tiling 数据结构定义
├── op_kernel                      // Kernel 侧实现（源码发布只打包此目录）
│   ├── CMakeLists.txt             // 无需修改
│   └── inplace_rsqrt.cpp          // [算子实现] 核函数实现
└── scripts                        // 算子包安装/升级脚本（无需修改）
    ├── install.sh
    └── upgrade.sh
```

## 构建

### 前置条件

- 装有昇腾 NPU 的 Linux 机器（x86_64 / aarch64）
- 已安装 CANN 工具包（默认路径 `/usr/local/Ascend/ascend-toolkit/latest`）
- cmake ≥ 3.19、python3

### 编译步骤

```bash
cd InplaceRsqrt

# 1. 修改 CMakePresets.json 中 ASCEND_CANN_PACKAGE_PATH 为实际 CANN 安装路径
#    （默认 /usr/local/Ascend/ascend-toolkit/latest，一致则无需修改）

# 2. 编译（自动完成 host/kernel 编译 + 打包）
./build.sh
```

编译成功后，在 `build_out/` 目录生成算子安装包：

```
build_out/custom_opp_<os>_<arch>.run     # 例如 custom_opp_linux_x86_64.run
```

## 部署

```bash
cd build_out
./custom_opp_*.run
```

安装完成后，算子部署至 `$ASCEND_OPP_PATH/vendors/customize/`：

```
customize
├── op_api        // aclnn 头文件与动态库（aclnn_inplace_rsqrt.h、libcust_opapi.so）
├── op_impl       // Kernel 二进制(.o)、Tiling 库、ops-info 配置
├── op_proto      // 算子原型库
├── scripts       // 算子包维护脚本
└── version.info
```

## 调用示例（aclnn）

```cpp
#include "acl/acl.h"
#include "aclnn_inplace_rsqrt.h"   // 随算子包部署，位于 op_api/include

// 设 xDesc/yDesc 为已创建的 aclnnLayout 张量描述, stream 为已创建 aclrtStream
// 原位调用: y 使用与 x 相同的缓冲区
void *workspace = nullptr;
size_t workspaceSize = 0;
void *execDesc = nullptr;

// 1. 计算 workspace 大小
ACL_CHECK(aclnnInplaceRsqrtGetWorkspaceSize(xDesc, yDesc, &execDesc,
                                            &workspace, &workspaceSize));
// 2. 申请 workspace 并执行（按实际返回值 malloc 后）
ACL_CHECK(aclnnInplaceRsqrt(execDesc, workspace, workspaceSize, stream));
```

> 具体函数签名以算子包中自动生成的 `aclnn_inplace_rsqrt.h` 为准。

## Kernel 实现要点

| 设计点 | 说明 |
|--------|------|
| 核间切分 | 以 128 元素（256B）为单位均衡分发，保证每核起始 GM 地址 256B 对齐 |
| 核内流水 | 每块 256 元素（512B），VECIN 双缓冲，下一块 DMA 与当前块向量计算重叠 |
| 原位写回 | `x(GM) → self(VECIN) → Rsqrt(tmp, VECCALC) → y(GM)`，全程无 local-to-local 拷贝 |
| L1 占用 | 每核 2×512B（输入双缓冲）+ 512B（tmp），共 1.5KB |
| 尾块处理 | 尾块长度为 UNIT(128 元素) 的倍数，满足 DataCopy 拷贝长度 16B 对齐 |

## 适配其他硬件

- 若只面向 Atlas A2（910B），可将 `CMakePresets.json` 的 `ASCEND_COMPUTE_UNIT`
  收窄为 `ascend910b`，并同步收窄 `op_host/inplace_rsqrt.cpp` 中的 `AddConfig` 列表，
  减少编译时间与包体积。
- Ascend 950 系列（dav-3510）上 `Rsqrt` 必须使用 config 原型（与 Atlas 系列的普通原型互斥），
  替换 `InplaceRsqrtCompute::Exec` 中的计算行：
  ```cpp
  constexpr RsqrtConfig rsqrtCfg = { RsqrtAlgo::INTRINSIC };
  AscendC::Rsqrt<DTYPE_Y, rsqrtCfg>(tmp, self, len);
  ```

## 来源说明

本工程基于 CANN 官方 AddCustom 算子样例
（gitee.com/ascend/samples → `operator/ascendc/tutorials/AddCustomSample`）改造：
构建体系文件（cmake/、scripts/、各级 CMakeLists.txt、build.sh、CMakePresets.json）未做修改，
仅替换了算子实现文件（op_host/、op_kernel/、framework/tf_plugin/ 下的算子相关文件）。
