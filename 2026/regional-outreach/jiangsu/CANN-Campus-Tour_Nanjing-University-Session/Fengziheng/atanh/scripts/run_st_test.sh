#!/bin/bash
# =============================================================================
# atanh自定义算子ST测试脚本（基于msopst工具，需要NPU硬件环境）
#
# 前提条件：
#   1. 已通过 bash build.sh install 完成算子包部署；
#   2. 已安装CANN开发套件（含msopst工具）；
#   3. NPU硬件环境可用。
#
# 用法：
#   bash scripts/run_st_test.sh                # 默认在Ascend910B1上执行
#   bash scripts/run_st_test.sh Ascend910B1    # 指定昇腾AI处理器型号
# =============================================================================
script_path=$(realpath $(dirname $0))
root_path=$(dirname ${script_path})
soc_version=${1:-Ascend910B1}

# ST测试用例执行依赖的环境变量，请根据CANN软件包实际安装路径修改
export DDK_PATH=${DDK_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
export NPU_HOST_LIB=${NPU_HOST_LIB:-${DDK_PATH}/runtime/lib64/stub}

case_json=${script_path}/atanh_case.json
out_dir=${root_path}/build_out/st_${soc_version}
mkdir -p ${out_dir}

msopst_bin=${DDK_PATH}/python/site-packages/bin/msopst
if [ ! -f ${msopst_bin} ]; then
    echo "[ERROR] 未找到msopst工具: ${msopst_bin}"
    echo "        请确认CANN软件包安装路径，或通过DDK_PATH环境变量指定"
    exit 1
fi

echo "[INFO] 进入msopst工具所在目录: $(dirname ${msopst_bin})"
cd $(dirname ${msopst_bin}) || exit 1

echo "[INFO] 生成测试用例并执行: case=${case_json} soc=${soc_version}"
./msopst run -i ${case_json} -soc ${soc_version} -out ${out_dir}
ret=$?
if [ ${ret} -ne 0 ]; then
    echo "[ERROR] ST测试执行失败，请检查日志与st_report.json"
else
    echo "[INFO] ST测试执行完成，测试报告保存在: ${out_dir}"
fi
exit ${ret}
