# ---------------------------------------------------------------------------
# add_custom operator - hardware configuration helper.
#
# Referenced by scripts/op_build.py / scripts/config.yaml to describe the
# target hardware. Adjust the SoC name to the chip you build for.
# ---------------------------------------------------------------------------

# Default target SoC. Override on the command line with --soc_version.
default_soc = "Ascend310P3"

# Supported SoCs commonly used for custom operator development.
supported_socs = [
    "Ascend310P3",
    "Ascend910B1",
    "Ascend910B3",
]

# Operator implementation version (Ascend C).
op_impl_version = "v9.0.RC1"
