# Atanh AscendC Operator

## Function

`Atanh` computes the elementwise inverse hyperbolic tangent, `y = atanh(x)`, for one rank-4 ND input tensor of type float16. The output has the same shape, format, and type as the input.

The implementation uses the Ascend C high-level `AscendC::Atanh` API. The API documentation specifies supported hardware and input-domain constraints. In particular, the documented valid ranges are `(-0.99, -0.001)` and `(0.001, 0.99)`; values outside those ranges may produce invalid results. This operator does not add clipping or domain conversion.

## Applicable environment

- Linux with a CANN toolkit that provides the Ascend C `Atanh` API and the custom operator CMake modules (`find_package(ASC)` / `npu_op_*`).
- The default build target is `ascend910b`. Change `ASCEND_SOC_SERIES` and the matching `AddConfig` in `op_host/atanh.cpp` to the installed device family when needed.
- The documented high-level Atanh API supports Atlas A2, Atlas A3, and Ascend 950 series; exact support depends on the installed CANN release and target product.

## Build

From this directory on the target Linux/CANN system:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

To select another supported target:

```bash
ASCEND_SOC_SERIES=ascend910b bash build.sh
```

The build uses CANN's `ASC` CMake package and produces the custom operator package under `build/`. Building was intentionally not performed while preparing this source project.

## Validation

After compiling and installing the package in a suitable CANN environment, validate the generated `aclnnAtanh` interface with a rank-4 float16 ND tensor whose values lie within the documented input ranges. Compare output values against a trusted host-side `atanh` reference with an appropriate float16 tolerance. For a source-only layout check, run `python3 scripts/validate_structure.py` from any directory.

This deliverable contains no separate `test/` or `tests/` directory. Test and validation helpers, if added, belong under `scripts/`.
