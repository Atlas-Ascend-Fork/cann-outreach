# add_custom（基于 CANNBot Skill 重新生成）

两个形状相同的二维张量 `[N2,N1]` 逐元素相加：`z = x + y`。输入和输出均为 **float16、ND**；不广播。

本工程以 CANNBot 的 `ascendc-direct-invoke-template` 技能内 `references/add_custom/` 为基准，保留 `op_kernel/`、`op_host/`、Tiling、CopyIn → Compute → CopyOut 和队列同步结构，完成 float16 适配。环境检查采用通过用户指定命令安装的 `ascendc-env-check`。

## 文件

```text
op_kernel/add_custom_kernel.asc   Ascend C 内核
op_kernel/add_custom_tiling.h     Host/Kernel 共用参数
op_host/add_custom.asc           Host 初始化、二维形状及文件校验、内核启动
CMakeLists.txt                   ASC 编译配置
build.sh                           编译、生成输入、运行、验证
scripts/gen_data.py              生成二维 float16 输入
scripts/golden.py                NumPy 参考计算
scripts/verify_result.py         结果验证
scripts/test_cases.py            多组实际设备测试入口
scripts/get_npu_arch.py          已安装环境检查技能的原版架构检测脚本
```

## 环境与编译命令

以下步骤在 **Linux 昇腾开发环境** 中执行。需要 CANN Toolkit、支持 `.asc` 和 `find_package(ASC)` 的毕昇编译器、CMake ≥ 3.16、Python 和 NumPy。只安装技能不会安装这些依赖。本工程是 KernelLaunch 直调工程，运行设备为 0。

```bash
# 用实际安装路径替换此示例。
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 查询实际目标，避免仅根据 npu-smi 的简略名称猜测型号。
python3 scripts/get_npu_arch.py --json

# 下面仅为检测结果是 2201、且当前编译器支持该目标时的示例。
# 若实际架构不同，按检测结果和当前 CANN 编译器支持范围修改。
export NPU_ARCH=dav-2201

cmake -S . -B build -DNPU_ARCH="$NPU_ARCH" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

**芯片及 CANN 版本尚未确定，不保证任意架构都能用同一编译器构建。** `--npu-arch` 的支持范围随编译器版本变化。若检测不到架构，请先在实际设备上配置 CANN/驱动；不要把示例 `dav-2201` 当成检测结果，也不要把旧式 `--cce-aicore-arch=dav-m300` 直接当成本工程 `NPU_ARCH` 参数。

## 运行

完整流程，示例形状 `[3,7]`：

```bash
bash build.sh 3 7
```

复用已经编译的程序：

```bash
bash build.sh --skip-build 3 7
```

上述脚本需要已配置 `ASCEND_HOME_PATH` 和 `NPU_ARCH`。默认不传形状时使用 `[8,2048]`。

也可手动运行：

```bash
python3 scripts/gen_data.py 3 7
./build/add_custom 3 7 build/test_data/x.bin build/test_data/y.bin build/test_data/output.bin
python3 scripts/verify_result.py build/test_data/output.bin build/test_data/golden.bin

# 在真实设备上执行全部测试案例：
python3 scripts/test_cases.py --exe ./build/add_custom
```

通用调用：`./build/add_custom N2 N1 x.bin y.bin z.bin`。两个输入文件均须恰好包含 `N2*N1` 个连续小端 float16 元素，没有文件头；输出形状同样为 `[N2,N1]`。零元素输入由 Host 跳过内核。此版 Host 限制总元素数不超过 `UINT32_MAX`，还需满足设备实际内存容量。

## 实现与验证

- 单核启动，每块 4096 个 half 元素；`AscendC::Add` 执行向量加法。
- `DataCopyPad` 只搬运真实元素，支持非对齐尾块，不要求调用方为 GM 张量额外填充；目标芯片必须支持该 API。
- 修正上游模板的块内地址推进：第 `i` 块从 `i*TILE_LENGTH` 处读取和写入。
- 保留模板的 Tiling 结构，Host 在本版固定使用一个核，避免依赖尚未确认的设备核数查询接口。
- 本次只生成直调工程，未引入 PyTorch 扩展或 OPP/GE/aclnn 注册包。

**本地已验证**：14 组顺序 CPU 替身测试通过，覆盖 0/1/15/16/17/21/4095/4096/4097/8191/8192/8193/10003/32768 元素、输入不被修改、真实输出边界保护；已复现并修正原模板在 4097 元素时重复处理第一块的问题。Python 脚本及 NumPy 参考/结果检查也已验证；错误或字节数无效的结果会使验证失败。

**验证限制**：顺序测试替身使用 float 代替 half、不模拟硬件流水，Host 的替身语法检查去掉了设备启动语法，因此只能检查普通 C++ 结构、循环和索引。已执行安装技能的架构检测脚本，本机返回未知架构且未发现 asys/DSMI/NPU。**尚未完成 CANN 编译、CANN CPU 仿真或 NPU 实测**，也未验证特殊浮点值和芯片精度。真实 float16 计算与同步需在目标环境运行测试确认。

## 模板来源与许可证

模板来源：https://gitcode.com/cann/cannbot-skills.git

来源提交：`6a648caf5cd59eb55b8d85a9700d369d31247b8e`

本工程由上游模板适配为二维 float16 输入、单核启动及非对齐尾块处理，并修正分块 GM 偏移。原许可证全文保留如下，适用于本工程上游模板派生文件。

```text
CANN Open Software License Agreement Version 2.0

This CANN Open Software License Agreement Version 2.0 (hereinafter referred to as this "Agreement") is a legal agreement between you and Huawei, and it governs your use, modification, or distribution of CANN Open Software (hereinafter referred to as "Software"). Please read this Agreement carefully.

If you are entering into this Agreement on behalf of a company or other legal entity, you represent that you have the legal authority to bind that entity to this Agreement, in which case "you" will mean the entity you represent.

BY DOWNLOADING, INSTALLING, OR USING THE SOFTWARE, YOU AGREE YOU HAVE FULLY UNDERSTOOD AND ACCEPTED THE TERMS CONTAINED HEREIN. IF YOU DO NOT AGREE TO ANY OF THE TERMS OF THIS AGREEMENT, OR IF YOU DO NOT QUALIFY FOR AGREEING TO THIS AGREEMENT, YOU ARE NOT AUTHORIZED TO AND SHALL NOT DOWNLOAD, INSTALL, OR MAKE ANY USE OF THE SOFTWARE.

1. Definition

1.1   Software means the APIs, source code files, binaries, and related documents of Compute Architecture for Neural Networks("CANN") that are licensable by Huawei, and provided and licensed under this Agreement.

1.2   Huawei AI Processors mean AI chipsets (i) branded with "Ascend", "Kirin"," Yueying" or other brands owned or controlled by Huawei; or (ii) manufactured (including have manufactured), supplied (including have supplied) or designed (including have designed) by Huawei.

2.  Grant of Intellectual Property Rights
2.1 Subject to the terms and conditions of this Agreement, including your full compliance thereof, Huawei hereby grants you a limited, worldwide, royalty-free, non-transferable, non-sublicensable, and revocable license for you to (i) download, use, modify, integrate, and distribute the Software or its derivative works for the purpose of developing software solely for use in systems with Huawei AI Processors and/or Software, and (ii) distribute any software developed based upon Software and/or its derivative works solely for use in systems with Huawei AI Processors and/or Software.

3.  Restrictions
3.1 You are not authorized to, and shall not use, modify, or distribute this Software or its derivative works for any other purposes than those expressly permitted by this Agreement. You shall not make any use of the Software or its derivative works to develop or distribute any software for use in systems with processors other than Huawei AI Processors. All rights not expressly granted herein are expressly reserved by Huawei.

3.2 You are not authorized to, and shall not remove, obscure, or alter any copyright or other notices in this Software or any part of it.

3.3 Distribution Restrictions
You may distribute the Software or its derivative works in any medium, whether in source or executable forms, for the purpose stipulated in Section 2; provided that you provide recipients with a copy of this Agreement, and retain all notices in the Software.

4. Disclaimer of Warranty and Limitation of Liability
THE SOFTWARE IS PROVIDED WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED. IN NO EVENT SHALL HUAWEI OR ANY OTHER COPYRIGHT HOLDER BE LIABLE TO YOU FOR ANY DAMAGES, INCLUDING, BUT NOT LIMITED TO ANY DIRECT, OR INDIRECT, SPECIAL OR CONSEQUENTIAL DAMAGES ARISING FROM YOUR USE OR INABILITY TO USE THE SOFTWARE, IN WHOLE OR IN PART, NO MATTER HOW IT IS CAUSED OR THE LEGAL THEORY IT IS BASED ON, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

5. Termination
5.1 This Agreement will continue to apply until terminated by either you or Huawei as described below:
a．You may terminate this Agreement by ceasing your use of the Software;
b.  Huawei may at any time, terminate this Agreement if: (i) you fail to comply with any term of this Agreement; or (ii) you directly or indirectly initiate any legal proceeding against any individual or entity by alleging that the Software or any part of it infringes your intellectual property rights.
5.2 By termination, all the rights granted to you under this Agreement are terminated, and you shall cease to use and delete this Software or any derivative works immediately. All rights granted to you under this Agreement shall hereby be void ab initio in the event of termination in accordance with Section 5.1. b above. Huawei reserves the right to pursue any and all legal remedies available to enforce the terms and conditions of this Agreement or to protect Huawei’s intellectual property rights for such breach or violation. All provisions shall survive the termination of this Agreement except for Section 2 and Section 3.3.

6. MISCELLANEOUS
If the application of any provision of this Agreement to any particular facts or circumstances is held to be invalid or unenforceable by a court of competent jurisdiction, then (a) the validity and enforceability of such provision as applied to any other particular facts or circumstances and the validity of other provisions of this Agreement shall not in any way be affected or impaired thereby and (b) such provision shall be enforced to the maximum extent possible so as to affect the intent of the you and Huawei and reformed without further action by you and Huawei to the extent necessary to make such provision valid and enforceable.

END OF THE TERMS AND CONDITIONS
```
