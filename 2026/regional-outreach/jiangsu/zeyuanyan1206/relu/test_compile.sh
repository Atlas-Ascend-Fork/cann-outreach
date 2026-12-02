#!/usr/bin/env bash
# =============================================================
# Relu 算子测试编译脚本（Windows Git Bash / Linux 通用）
#
# 作用：本机没有 CANN Toolkit 时，用最小化的 stub 头文件代替
#       AscendC 真实头文件，对 op_host / op_kernel 两侧代码做
#       纯 C++ 语法检查（-fsyntax-only）。
# 注意：这只验证语法与自身逻辑一致性，不能验证 AscendC API
#       的真实签名；真实编译验证需在 Linux + CANN 环境进行。
# =============================================================
set -u
cd "$(dirname "$0")"

STUBS="build/stubs"
FAIL=0

echo "=============================================="
echo " Relu 算子测试编译（stub 语法检查）"
echo "=============================================="

# ---------- [1/4] 工具检查 ----------
echo "== [1/4] 工具检查 =="
if ! command -v g++ >/dev/null 2>&1; then
    echo "错误: 未找到 g++，请先安装 MinGW-w64 工具链（Windows）或 gcc-c++（Linux）"
    exit 1
fi
echo "g++: $(g++ --version | head -1)"

# ---------- [2/4] 生成 stub 头文件 ----------
echo "== [2/4] 生成 stub 头文件 =="
mkdir -p "$STUBS/register" "$STUBS/kernel_tiling"

cat > "$STUBS/register/tilingdata_base.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
namespace optiling {
class TilingDataBase {
public:
    size_t GetDataSize() const { return sizeof(*this); }
    void SaveToBuffer(void *data, size_t capacity) const { (void)data; (void)capacity; }
    void ParseFromBlobs(void *data) { (void)data; }
};
} // namespace optiling
#define BEGIN_TILING_DATA_DEF(name) class name : public optiling::TilingDataBase { public:
#define TILING_DATA_FIELD(type, field) type field; void set_##field(type v) { field = v; }
#define END_TILING_DATA_DEF };
#define REGISTER_TILING_DATA_CLASS(op, cls) using TilingDataOf_##op = cls;
EOF

cat > "$STUBS/register/op_def_registry.h" <<'EOF'
#pragma once
#include <initializer_list>
namespace ge {
enum DataType { DT_FLOAT16 };
enum Format { FORMAT_ND };
enum graphStatus { GRAPH_SUCCESS = 0, GRAPH_FAILED = 1 };
struct InferShapeContextFunc  { template <class F> InferShapeContextFunc(F) {} };
struct SimpleInferDataTypeFunc { template <class F> SimpleInferDataTypeFunc(F) {} };
} // namespace ge
enum ParamType { REQUIRED };
namespace gert {
class Shape {
public:
    size_t GetDimNum() const { return 4; }
    long long GetDim(size_t) const { return 1; }
};
class StorageShape {
public:
    const Shape &GetStorageShape() const { static Shape s; return s; }
};
class InferShapeContext {
public:
    const Shape *GetInputShape(int) { static Shape s; return &s; }
    Shape *GetOutputShape(int) { static Shape s; return &s; }
};
class InferDataTypeContext {
public:
    ge::DataType GetInputDataType(int) { return ge::DT_FLOAT16; }
    void SetOutputDataType(int, ge::DataType) {}
};
class RawTilingData {
public:
    void *GetData() { return nullptr; }
    size_t GetCapacity() { return 0; }
    void SetDataSize(size_t) {}
};
class TilingContext {
public:
    const StorageShape *GetInputShape(int) { static StorageShape s; return &s; }
    void SetBlockDim(int) {}
    RawTilingData *GetRawTilingData() { static RawTilingData r; return &r; }
};
} // namespace gert
class OpDef {
public:
    explicit OpDef(const char *) {}
    class IO {
    public:
        IO &ParamType(ParamType) { return *this; }
        IO &DataType(std::initializer_list<ge::DataType>) { return *this; }
        IO &Format(std::initializer_list<ge::Format>) { return *this; }
    };
    IO Input(const char *) { return IO{}; }
    IO Output(const char *) { return IO{}; }
    OpDef &SetInferShape(ge::InferShapeContextFunc) { return *this; }
    OpDef &SetInferDataType(ge::SimpleInferDataTypeFunc) { return *this; }
};
struct OpDefRegister { template <class F> OpDefRegister &Tiling(F) { return *this; } };
#define OP_ADD(name) static name register_##name(#name);
#define IMPL_OP(name) static OpDefRegister impl_op_##name = OpDefRegister()
EOF

cat > "$STUBS/register/op_impl_registry.h" <<'EOF'
#pragma once
#include "op_def_registry.h"
EOF

cat > "$STUBS/kernel_operator.h" <<'EOF'
#pragma once
#include <cstdint>
#define __aicore__
#define __gm__
#define __global__
#define GM_ADDR uint8_t *
namespace AscendC {
using half = float; // 语法检查桩：仅需可由 float 构造
enum class QuePosition { VECIN, VECOUT, VECCALC };
template <class T>
class LocalTensor {
public:
    LocalTensor() = default;
    T *operator[](int) { return nullptr; }
};
template <class T>
class GlobalTensor {
public:
    void SetGlobalBuffer(T *, uint32_t) {}
    T *operator[](int) { return nullptr; }
};
class TPipe {
public:
    template <class Q> void InitBuffer(Q &, int, uint32_t) {}
    template <class B> void InitBuffer(B &, uint32_t) {}
};
template <QuePosition P, int N>
class TQue {
public:
    template <class T> LocalTensor<T> AllocTensor() { return {}; }
    template <class T> LocalTensor<T> DeQue() { return {}; }
    template <class T> void EnQue(LocalTensor<T>) {}
    template <class T> void FreeTensor(LocalTensor<T>) {}
};
template <QuePosition P>
class TBuf {
public:
    template <class T> LocalTensor<T> Get() { return {}; }
};
template <typename T> void DataCopy(LocalTensor<T>, T *, uint32_t) {}
template <typename T> void DataCopy(T *, LocalTensor<T>, uint32_t) {}
template <typename T> void Duplicate(LocalTensor<T>, T, uint32_t) {}
template <typename T> void Max(LocalTensor<T>, LocalTensor<T>, LocalTensor<T>, uint32_t) {}
inline uint32_t GetBlockNum() { return 1; }
inline uint32_t GetBlockIdx() { return 0; }
} // namespace AscendC
EOF

cat > "$STUBS/kernel_tiling/kernel_tiling.h" <<'EOF'
#pragma once
#include "register/tilingdata_base.h"
// 桩实现：真实 CANN 中该宏按注册的 tiling 类自动推导类型
#define GET_TILING_DATA(name, tiling) optiling::TilingDataOf_Relu name;
EOF

echo "stub 头文件已生成到 $STUBS/"

# ---------- [3/4] host 侧语法检查 ----------
echo "== [3/4] host 侧语法检查 (op_host/*.cpp) =="
if g++ -fsyntax-only -std=c++14 -I"$STUBS" -Iop_host op_host/*.cpp; then
    echo "  host 侧: PASS"
else
    echo "  host 侧: FAIL"
    FAIL=1
fi

# ---------- [4/4] kernel 侧语法检查 ----------
echo "== [4/4] kernel 侧语法检查 (op_kernel/*.cpp) =="
if g++ -fsyntax-only -std=c++14 -I"$STUBS" -Iop_host op_kernel/*.cpp; then
    echo "  kernel 侧: PASS"
else
    echo "  kernel 侧: FAIL"
    FAIL=1
fi

# ---------- 附加：验证脚本语法 ----------
if command -v python >/dev/null 2>&1; then
    if python -m py_compile scripts/verify_result.py 2>/dev/null; then
        echo "verify_result.py: PASS"
    else
        echo "verify_result.py: FAIL"
        FAIL=1
    fi
fi

echo "=============================================="
if [ "$FAIL" -eq 0 ]; then
    echo " 测试编译全部通过（stub 语法层面）"
else
    echo " 存在失败项，请根据上方报错修正"
fi
echo "=============================================="
exit $FAIL
