cmake_minimum_required(VERSION 3.19.0)
project(VerifyAddCustom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Both the CANN environment and the installed operator package environment must
# be sourced before configuring (see scripts/run_verify.sh).
if(NOT DEFINED ENV{ASCEND_HOME_PATH} AND NOT DEFINED ENV{ASC_HOME_PATH})
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        message(FATAL_ERROR
            "CANN environment not set. Source it first, e.g.:\n"
            "  source /usr/local/Ascend/ascend-toolkit/set_env.bash\n"
            "  source ${HOME}/vendors/customize/bin/set_env.bash")
    endif()
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    set(ASCEND_PATH "$ENV{ASC_HOME_PATH}")
endif()

# Installed operator package layout after:
#   ./build/<package>.run --install-path=${HOME}/
#   ${HOME}/vendors/customize/{opapi,opbase,opproto,include,bin}
set(VENDOR_DIR "$ENV{HOME}/vendors/customize" CACHE PATH
    "Install root of the add_custom operator package (vendors/customize)")
if(NOT EXISTS "${VENDOR_DIR}/opapi")
    message(FATAL_ERROR
        "Operator package not found under ${VENDOR_DIR}.\n"
        "Install it first:\n"
        "  ./build/<package>.run --install-path=${HOME}/\n"
        "Then source ${VENDOR_DIR}/bin/set_env.bash")
endif()

add_executable(verify_add_custom verify.cpp)
target_include_directories(verify_add_custom PRIVATE
    "${ASCEND_PATH}/include"
    "${VENDOR_DIR}/include"
)
target_link_directories(verify_add_custom PRIVATE
    "${ASCEND_PATH}/lib64"
)
target_link_libraries(verify_add_custom PRIVATE
    acl_rt
    ascendcl
    "${VENDOR_DIR}/opapi/libcust_opapi.so"
    "${VENDOR_DIR}/opbase/libcust_opbase.so"
    pthread
)
