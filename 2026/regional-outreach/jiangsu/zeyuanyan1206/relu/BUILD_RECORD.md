# Relu 算子编译验证记录

日期：2026-11-22
环境：Windows（Git Bash / MINGW64），WinLibs GCC 16.2.0，CMake 4.3.2
说明：本机无 CANN Toolkit（仅发布 Linux 版），因此采用两阶段验证方式。

---

## 第一次验证：stub 语法检查（test_compile.sh）

- 方式：脚本生成最小化 AscendC API 桩头文件（build/stubs/），用
  g++ -fsyntax-only 对两侧代码做纯语法检查
- 结果：
  - host 侧（op_host/*.cpp）  : PASS
  - kernel 侧（op_kernel/*.cpp）: PASS
  - scripts/verify_result.py   : PASS
- 本阶段发现并修复的真实代码问题：
  1. op_host/relu.cpp InferShape 将指针绑定给引用，已改为官方范式
     的指针写法并增加判空

## 第二次验证：真实 CMake 全流程（配置 → 编译 → 链接）

- 方式：CMake 4.3.2 + "MinGW Makefiles" 生成器，ASCEND_CANN_PACKAGE_PATH
  指向临时假 CANN 目录树（stub 头文件 + ar 生成的空库文件）
- 结果：
  - CMake 配置            : PASS（CMakeLists 逻辑完整走通）
  - host 侧编译           : PASS
  - host 侧链接           : PASS，产出 libophost_relu.dll
  - kernel 侧             : 未编译（AscendC kernel 必须走 Linux 的
    ccec 工具链；stub 语法层面已通过）
- 测试产物（build/ 目录）已在验证后删除，均为可再生成的临时文件

---

## 结论与遗留事项

- host 侧代码通过真实编译器的完整流程验证（配置/编译/链接）
- kernel 侧仅完成语法层面验证，**最终正确性需在 Linux + CANN
  环境编译并由 ST 测试确认**
- 真机编译时的已知风险点（详见 README.md）：
  1. 头文件路径可能随 CANN 版本差异需要微调
  2. 链接库名（graph/ge_runner/register/platform）在旧版本可能不同
  3. GET_TILING_DATA 两参宏依赖 tiling 注册类，CANN 7.0 前版本行为可能不同
  4. 数据量需满足 totalLength 被 tileNum(8) 整除且 tileLength 为
     16 的倍数（DataCopy 32B 对齐），建议测试 shape 如 [4,8,16,32]
