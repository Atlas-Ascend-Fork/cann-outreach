# Relu Ascend C Operator

## Operator Function

This project implements a **Relu** operator using the **Ascend C** framework.

- **Operator name**: `Relu`
- **Input**: one input tensor
- **Output**: one output tensor
- **Shape**: 4-dimensional ND format, e.g. `[N4, N3, N2, N1]`
- **Data type**: `float16` (half precision)
- **Formula**: `output[i] = max(input[i], 0)`

## Applicable Environment

- Ascend CANN toolkit (recommended: CANN 7.0 or above)
- Supported chips: `Ascend910`, `Ascend910B`, `Ascend310P` and other Ascend NPU chips supported by Ascend C
- Build environment: Linux with bash, cmake >= 3.16, C++17 compiler

### Environment Variables

Before building, make sure the CANN environment is sourced:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

This sets:

- `ASCEND_CANN_INSTALL_PATH` — CANN installation root
- `ASCEND_TOOLKIT_HOME` — toolkit home directory
- `ASCEND_HOME_PATH` — legacy compatibility path

If `ASCEND_CHIP_VERSION` is not set, the build defaults to `ascend910b`.

## Build Commands

### One-step build

```bash
cd relu_ascendc
chmod +x build.sh
./build.sh
```

### Manual build

```bash
mkdir -p build && cd build
cmake .. -DASCEND_CANN_INSTALL_PATH="${ASCEND_CANN_INSTALL_PATH}" -DASCEND_CHIP_VERSION="ascend910b"
cmake --build . --parallel
```

### Clean build artifacts

```bash
rm -rf build
```

## Verification Method

After building the operator package, run the verification script under `scripts/`:

```bash
cd scripts
bash verify_relu.sh
```

The verification script:

1. Generates a random `float16` input tensor with shape `[N4, N3, N2, N1]`.
2. Runs the Relu operator on the Ascend device.
3. Compares the device output with a CPU reference implementation (`max(x, 0)`).
4. Reports PASS / FAIL and the maximum absolute error.

You may also run the standalone Python verification (requires `msadapter` or direct `acl` bindings):

```bash
python scripts/test_relu.py --shape 2,3,4,5
```

## Project Structure

```
relu_ascendc/
├── CMakeLists.txt          # Top-level build configuration
├── build.sh                 # Build entry script
├── README.md
├── op_host/                 # Host-side operator registration and tiling
│   ├── CMakeLists.txt
│   ├── relu_host.cpp        # Op host: proto, infer shape/dtype, tiling
│   └── relu_tiling.h        # Tiling parameter header
├── op_kernel/              # Kernel-side Ascend C implementation
│   ├── CMakeLists.txt
│   └── relu_kernel.cpp     # Ascend C kernel source
└── scripts/                 # Helper scripts and tests
    ├── verify_relu.sh
    └── test_relu.py
```

## Notes

- This project delivers source files only. It does not include pre-built binaries, logs, cache, archives or Git metadata.
- The kernel processes the input as a flat contiguous buffer of shape `[N4, N3, N2, N1]` in ND format.
- Tiling splits the total element count across AI Core blocks to maximize throughput.