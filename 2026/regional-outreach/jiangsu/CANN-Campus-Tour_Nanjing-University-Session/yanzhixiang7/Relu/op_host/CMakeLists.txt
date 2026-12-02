# Relu算子host/kernel模块构建
# add_modules_sources 为CANN算子库构建系统提供的宏：
# - OPTYPE：算子文件命名（小写下划线形式），对应 op_kernel/relu.cpp 与 op_host 下 relu_*.cpp
# - ACLNNTYPE aclnn：生成aclnn调用接口（aclnnRelu / aclnnReluGetWorkspaceSize）
add_modules_sources(OPTYPE relu ACLNNTYPE aclnn)
