#include "acl/acl.h"
#include <vector>
#include <fstream>
#include <cstdio>
extern "C" int run_leaky(void*,void*,void*,aclrtStream);
#define TRY(x) do { int ret=(x); if(ret){fprintf(stderr,"%s: %d\n",#x,ret);return 1;} } while(0)
int main(){
    const size_t n=8*200*1024, bytes=n*sizeof(float);
    std::vector<float> data(n);
    float slope=0.1f;
    std::ifstream input("x.bin",std::ios::binary);
    if(!input.read((char*)data.data(),bytes))return 2;
    TRY(aclInit(nullptr));
    TRY(aclrtSetDevice(0));
    aclrtStream stream;
    TRY(aclrtCreateStream(&stream));
    void *x,*a,*y;
    TRY(aclrtMalloc(&x,bytes,ACL_MEM_MALLOC_NORMAL_ONLY));
    TRY(aclrtMalloc(&a,sizeof(float),ACL_MEM_MALLOC_NORMAL_ONLY));
    TRY(aclrtMalloc(&y,bytes,ACL_MEM_MALLOC_NORMAL_ONLY));
    TRY(aclrtMemcpy(x,bytes,data.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
    TRY(aclrtMemcpy(a,sizeof(float),&slope,sizeof(float),ACL_MEMCPY_HOST_TO_DEVICE));
    TRY(run_leaky(x,a,y,stream));
    TRY(aclrtMemcpy(data.data(),bytes,y,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
    std::ofstream file("output.bin",std::ios::binary);
    if(!file.write((char*)data.data(),bytes))return 3;
    TRY(aclrtFree(x));
    TRY(aclrtFree(a));
    TRY(aclrtFree(y));
    TRY(aclrtDestroyStream(stream));
    TRY(aclrtResetDevice(0));
    TRY(aclFinalize());
    return 0;
}
