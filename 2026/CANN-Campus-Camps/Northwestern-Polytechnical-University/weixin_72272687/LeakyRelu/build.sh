#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source set_env.sh first}"
gen=$(command -v msopgen || echo "$ASCEND_HOME_PATH/python/site-packages/bin/msopgen")
if [[ -e generated ]]; then echo "请先备份并移走 generated 目录再重新构建"; exit 1; fi
"$gen" gen -i "$PWD/op.json" -c "ai_core-${SOC_VERSION:-Ascend910B3}" -lan cpp -out "$PWD/generated" -f aclnn
cp host.cpp generated/op_host/leaky_relu_custom.cpp
cp leaky_relu_custom_tiling.h generated/op_host/
cp leaky_relu_custom.cpp generated/op_kernel/
cd generated
python3 - <<'PY'
import json
from pathlib import Path
p = Path('CMakePresets.json')
config = json.loads(p.read_text())
for preset in config['configurePresets']:
    variables = preset.setdefault('cacheVariables', {})
    variables['ENABLE_BINARY_PACKAGE'] = dict(type='BOOL', value='True')
    variables['vendor_name'] = dict(type='STRING', value='lab_leaky')
p.write_text(json.dumps(config, indent=2))
PY
bash build.sh
find . -name '*.run'
