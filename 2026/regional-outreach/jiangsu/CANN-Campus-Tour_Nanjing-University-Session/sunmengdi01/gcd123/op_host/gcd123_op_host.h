#ifndef GCD123_OP_HOST_H
#define GCD123_OP_HOST_H

#include <cstdint>
#include <vector>

// Tiling 数据结构
struct TilingData {
    int64_t block_factor;    // 分块因子
    int64_t base_factor;     // 基础因子
    int64_t repeat_times;    // 重复次数
    int64_t core_num;        // 核心数量
};

// 算子 Host 侧基类
class OpHost {
public:
    OpHost(const std::string& opName) : opName_(opName) {}
    virtual ~OpHost() = default;
    
    virtual int Init() = 0;
    virtual int Execute() = 0;
    virtual int Release() = 0;
    
    const std::string& GetOpName() const { return opName_; }

protected:
    std::string opName_;
};

#endif // GCD123_OP_HOST_H