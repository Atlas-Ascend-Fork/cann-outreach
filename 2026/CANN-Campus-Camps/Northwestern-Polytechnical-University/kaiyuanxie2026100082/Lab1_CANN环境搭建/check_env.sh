#!/usr/bin/env bash
# HiDevLab 预装镜像检查。只查询环境，不安装或更改软件。
set -eo pipefail
printf 'CPU: %s\n' "$(uname -m)"
printf 'CANN: %s\n' "${ASCEND_HOME_PATH:?请先加载 CANN 环境变量}"
for tool in gcc g++ make cmake python3 atc bisheng npu-smi; do
    command -v "$tool" || { echo "Missing: $tool" >&2; exit 1; }
done
cmake --version
python3 --version
python3 -m pip --version
npu-smi info

python3 - <<'PY'
import ctypes as ct
import subprocess
from importlib.metadata import version

v = subprocess.check_output(['cmake', '--version'], text=True).split()[2]
if tuple(map(int, v.split('.')[:2])) < (3, 16):
    raise SystemExit('CMake >= 3.16 required')
packages = ('attrs cython numpy decorator sympy cffi pyyaml pathlib2 '
            'psutil protobuf scipy requests absl-py')
for name in packages.split():
    print(name, version(name))

# 通过 CANN 运行时查询容器可见的设备数，不重置设备。
acl = ct.CDLL('libascendcl.so')
def check(fn, *args):
    code = fn(*args)
    if code != 0:
        raise SystemExit(f'{fn.__name__} failed: {code}')

check(acl.aclInit, None)
try:
    count = ct.c_uint32()
    check(acl.aclrtGetDeviceCount, ct.byref(count))
    print('Visible NPU count:', count.value)
    if not count.value:
        raise SystemExit('No visible NPU')
finally:
    check(acl.aclFinalize)
print('[PASS] Lab1 CANN')
PY
