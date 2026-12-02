#!/bin/bash
# =============================================================================
# atanh自定义算子构建入口脚本
#
# 用法：
#   bash build.sh          # 编译 + 打包，生成build_out/custom_opp_<os>_<arch>.run
#   bash build.sh install  # 编译打包后，执行安装脚本部署到OPP算子库
#   bash build.sh clean    # 清理build_out编译产物
#
# 环境变量（均可选，未设置时使用默认值）：
#   ASCEND_CANN_PACKAGE_PATH  CANN软件包安装路径，默认/usr/local/Ascend/latest
#   ASCEND_COMPUTE_UNIT       目标AI处理器型号，默认"ascend910b;ascend910"
# =============================================================================
script_path=$(realpath $(dirname $0))

target=build
if [ "$1"x != ""x ]; then target=$1; fi

# 清理编译产物
case ${target} in
    clean)
        rm -rf ${script_path}/build_out
        echo "[INFO] 编译产物已清理"
        exit 0
        ;;
esac

# CANN软件包路径与目标型号
ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/latest}
ASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT:-"ascend910b;ascend910"}

if [ ! -d ${ASCEND_CANN_PACKAGE_PATH} ]; then
    echo "[ERROR] CANN软件包路径不存在: ${ASCEND_CANN_PACKAGE_PATH}"
    echo "        请通过环境变量ASCEND_CANN_PACKAGE_PATH指定实际路径，例如："
    echo "        export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

# 编译
mkdir -p build_out
cd build_out || exit 1

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} \
    -DASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" \
    -Dvendor_name=customize
if [ $? -ne 0 ]; then
    echo "[ERROR] cmake配置失败"
    exit 1
fi

cmake --build . --target all -j16
if [ $? -ne 0 ]; then
    echo "[ERROR] 编译失败"
    exit 1
fi

# 安装到staging目录（干净的打包根目录）
cmake --install .
if [ $? -ne 0 ]; then
    echo "[ERROR] 安装失败"
    exit 1
fi

# 获取系统信息，生成安装包名custom_opp_<os>_<arch>.run
sys_name=$(grep -i ^id= /etc/os-release | sed 's/id=//i; s/"//g' | tr -d '\n')
arch=$(uname -m)
SYSTEM_INFO=${sys_name}_${arch}
run_file=custom_opp_${SYSTEM_INFO}.run

# 通过makeself将staging目录打包为自解压安装包
cd staging || exit 1
bash ${script_path}/scripts/makeself.sh --gzip --complevel 4 --nomd5 --sha256 \
    . ${script_path}/build_out/${run_file} "version:1.0" ./install.sh
if [ $? -ne 0 ]; then
    echo "[ERROR] 打包失败"
    exit 1
fi
cd ${script_path} || exit 1

echo ""
echo "[INFO] 编译打包完成，安装包: ${script_path}/build_out/${run_file}"
echo "[INFO] 安装目录: ${script_path}/build_out/staging/packages/vendors/customize/"
echo "[INFO] 部署到OPP算子库请执行: bash build.sh install"

# 部署安装包到OPP算子库
if [ ${target} = "install" ]; then
    cd ${script_path}/build_out || exit 1
    ./${run_file}
    if [ $? -ne 0 ]; then
        echo "[ERROR] 算子包部署失败"
        exit 1
    fi
    echo "[INFO] 算子包部署完成，如指定了--install-path安装路径，使用算子前请执行："
    echo "       source <安装路径>/vendors/customize/bin/set_env.bash"
fi

exit 0
