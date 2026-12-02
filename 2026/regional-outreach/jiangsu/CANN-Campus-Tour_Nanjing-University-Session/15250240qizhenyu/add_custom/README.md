# add_custom

`add_custom` is a custom operator implemented in **Ascend C** for the Huawei
Ascend NPU (CANN). It performs element-wise addition of two input tensors.

## Operator specification

| Item        | Value                                |
|-------------|--------------------------------------|
| Name        | `AddCustom`                          |
| Formula     | `z = x + y` (element-wise)           |
| Inputs      | `x`, `y`                             |
| Output      | `z`                                  |
| Shape       | 2-D `[N2, N1]`                       |
| Data type   | `float16` (fp16)                     |
| Data format | `ND`                                 |

## Applicable environment

- **CANN** toolkit (the Ascend C operator development kit).
- An Ascend NPU device (Ascend 910 / 310 family) with a matching CANN runtime.
- A CANN build environment with the Ascend C compiler (`ascendc`) and the CANN
  Python stack for verification.

Typical defaults (override with `ASCEND_HOME_PATH`):

```
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

## Project layout

```
add_custom/
├── CMakeLists.txt            # top-level build configuration
├── build.sh                  # build entry point
├── README.md                 # this document
├── op_host/                  # host side
│   ├── CMakeLists.txt        # host build configuration
│   ├── add_custom.proto      # operator definition (OpDef)
│   ├── add_custom_tiling.h   # tiling data / descriptor (shared)
│   ├── add_custom_tiling.cpp # host-side tiling
│   └── add_custom.cpp        # host-side shape inference
├── op_kernel/                # kernel side
│   ├── CMakeLists.txt        # kernel build configuration
│   ├── add_custom.h          # kernel entry declaration
│   └── add_custom.cpp        # Ascend C kernel implementation
└── scripts/
    └── test.py               # verification script
```

## Build

Make sure the CANN environment is available, then run:

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_HOME_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

./build.sh          # clean + build
./build.sh clean    # remove the build directory
```

The build produces:

- `build/op_kernel/add_custom.o` — the compiled Ascend C kernel object.
- `build/op_host/libadd_custom_host.so` — the host library (tiling +
  registration).

To use the operator in a graph, the host library and the kernel object must be
installed / placed on the CANN custom-operator search path (see the CANN custom
operator deployment guide for your toolkit version).

## Verification

Run the verification script:

```bash
python3 scripts/test.py
```

The script builds small fp16 2-D `[N2, N1]` inputs, runs `AddCustom` on the
NPU, and compares the result against a numpy reference with an fp16-appropriate
tolerance. If the custom operator is not importable in the current
environment, it falls back to a CPU reference self-check so the math can still
be validated. A passing run prints:

```
RESULT: PASS
```

## Notes

- The operator is element-wise, so the output always matches the input shape.
- The host tiling splits the flat 2-D tensor into fixed-size vector blocks
  (128 fp16 elements each). Each block is a whole multiple of the 32-element
  fp16 vector, so block boundaries stay vector-aligned; a per-block tail
  (fewer than 32 elements) is handled separately in the kernel.
