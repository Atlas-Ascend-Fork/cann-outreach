# AddCustom 算子

Ascend C 实现逐元素加法 `z = x + y`。输入 `x` 和 `y` 是同形状的二维 `float16` 张量，格式为 `ND`。输出 `z` 保持相同形状和类型。框架注册名为 `AddCustom`，核函数名为 `add_custom`。

| 目录或文件 | 作用 |
| --- | --- |
| `op_host/` | 注册算子，推导输出形状，限制输入规格并计算分块参数 |
| `op_kernel/` | 按向量核编号处理不同区间，执行搬入、向量加法和搬出 |
| `scripts/gen_and_check.py` | 生成二进制输入与参考结果，逐元素校验二进制输出 |
| `build.sh`、`CMakeLists.txt` | 构建算子二进制和安装包 |

Host 按可用的向量核数量分配 32 字节数据组。只有最后一组可能不足 32 字节。核内每批最多处理 1024 个 `float16` 元素。整块用 `DataCopy`，尾块用 `DataCopyPad`，只将有效结果写回。

## 构建与部署

构建目标为 Linux 上的 CANN 9.x 和昇腾 910B。需要 CANN Toolkit 提供的 ASC CMake 模块、CMake 3.19 或更新版本及相应主机编译工具。根据实际安装位置加载环境脚本，然后在工程根目录构建。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

构建结果位于 `build/`。在有权限的昇腾验证环境中，将生成的算子安装包部署到已加载的 CANN 环境，并按该环境的自定义算子库加载方式运行测试。算子包 vendor 名称为 `training_add_custom`。

## 验证

Python 3.8 或更新版本可生成二进制数据。这里各生成一组 32 字节对齐的数据和一组含尾块的数据。

```bash
python3 scripts/gen_and_check.py gen --shape 4 256 --data-dir build/aligned
python3 scripts/gen_and_check.py gen --shape 3 5 --data-dir build/tail
```

参照 [CANN 的 ACLNN 自定义算子运行示例](https://asc.gitcode.com/guide/programming_guide/advanced_programming/aclnn_operator_development/aclnn_quick_start.html)，用生成的 `aclnn_add_custom.h` 调用 `aclnnAddCustomGetWorkspaceSize` 和 `aclnnAddCustom`。两次运行分别使用上述形状及对应目录中的 `x.bin` 和 `y.bin`。同步执行流后，将输出复制回 Host 并保存为对应的 `out.bin`，再比对参考结果。

```bash
python3 scripts/gen_and_check.py check build/aligned/out.bin --data-dir build/aligned
python3 scripts/gen_and_check.py check build/tail/out.bin --data-dir build/tail
```

校验会比对文件字节数和每个 `float16` 值。算子编译、安装和 NPU 运行需在对应的昇腾环境中验证。
