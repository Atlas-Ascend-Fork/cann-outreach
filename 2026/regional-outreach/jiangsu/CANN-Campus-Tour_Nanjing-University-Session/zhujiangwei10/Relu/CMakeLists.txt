cmake_minimum_required(VERSION 3.16)
project(ReluAscendC LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(ASCEND_COMPUTE_UNIT ascend910b)
set(package_name course_relu)

find_package(ASC REQUIRED
    HINTS "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE False
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH "${CMAKE_BINARY_DIR}"
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
