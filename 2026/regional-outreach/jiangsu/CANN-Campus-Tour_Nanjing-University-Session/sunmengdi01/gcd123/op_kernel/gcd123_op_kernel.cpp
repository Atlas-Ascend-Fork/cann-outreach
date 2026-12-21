#include "gcd123_op_kernel.h"
#include <ascendc/op_kernel.h>

using namespace AscendC;

// GCD123 算子 Kernel 侧实现
class Gcd123Kernel : public OpKernel {
public:
    Gcd123Kernel() : OpKernel("Gcd123") {}

    // Kernel 执行入口
    int Process() override {
        // 获取输入输出数据指针
        __local_accessor<half> selfLocal(LOCAL_SIZE);
        __local_accessor<half> otherLocal(LOCAL_SIZE);
        __local_accessor<half> outLocal(LOCAL_SIZE);
        
        // 执行 GCD 计算
        for (int i = 0; i < blockSize_; ++i) {
            half a = selfLocal.Get(i);
            half b = otherLocal.Get(i);
            
            // 使用欧几里得算法计算 GCD
            half result = ComputeGCD(a, b);
            outLocal.Set(i, result);
        }
        
        return 0;
    }

private:
    // 计算两个 float16 数的最大公约数
    half ComputeGCD(half a, half b) {
        // 处理边界情况
        if (a == 0) return b;
        if (b == 0) return a;
        
        // 使用辗转相除法
        while (b != 0) {
            half temp = b;
            b = Fmod(a, b);
            a = temp;
        }
        
        return a;
    }
    
    static constexpr int LOCAL_SIZE = 1024;
};

// 注册 Kernel
extern "C" {
    OpKernel* CreateGcd123Kernel() {
        return new Gcd123Kernel();
    }
    
    void DestroyGcd123Kernel(OpKernel* opKernel) {
        delete opKernel;
    }
}