#ifndef GCD123_OP_KERNEL_H
#define GCD123_OP_KERNEL_H

#include <cstdint>
#include <string>

// Kernel 基类
class OpKernel {
public:
    OpKernel(const std::string& kernelName) 
        : kernelName_(kernelName), blockSize_(0) {}
    virtual ~OpKernel() = default;
    
    virtual int Process() = 0;
    
    const std::string& GetKernelName() const { return kernelName_; }
    
protected:
    std::string kernelName_;
    int blockSize_;
};

#endif // GCD123_OP_KERNEL_H