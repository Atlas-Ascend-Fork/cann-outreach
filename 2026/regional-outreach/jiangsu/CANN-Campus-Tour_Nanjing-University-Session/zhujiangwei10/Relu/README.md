# Ascend C Relu 算子

`Relu` 对输入张量逐元素计算 `y = max(x, 0)`。算子接收一个输入 `x`，产生一个输出 `y`。

| 张量 | Shape | 数据类型 | 数据格式 |
| --- | --- | --- | --- |
| 输入 `x` | `[N4, N3, N2, N1]` | `float16` | 连续 `ND` |
| 输出 `y` | 与输入相同 | `float16` | 连续 `ND` |

Host 校验实际形状为四维，推导输出形状和类型，并按可用 Vector 核数分配连续数据块。Kernel 使用 `AscendC::Relu` 计算。对于不足 32 字节对齐的末块，`DataCopyPad` 在片上补齐，写回时只搬运有效元素。任一轴长度为 0 时，输出为空张量。

## 适用环境

- Linux 上的 CANN 9.0 开发环境，安装与 Ascend 910B 匹配的 Toolkit 和算子包。
- Ascend 910B 设备及匹配的驱动和固件。上板验证需要可用设备。
- Bash、CMake 3.16 或更新版本、Make、支持 C++17 的编译器及 CANN 工具链所需的 Python 环境。

## 编译和部署

在 Linux 上进入工程根目录，加载安装位置对应的 CANN 环境。下面以默认 CANN 安装位置为例。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

编译目标是 `ascend910b`。默认在工程的同级目录 `../Relu-build` 生成 `custom_opp_*.run` 安装包。也可用 `BUILD_JOBS=4 bash build.sh /absolute/path/to/build` 指定并行数及输出目录。

将安装包部署到构建目录下的独立位置。以下命令假定使用默认构建目录。

```bash
build_dir=$(cd ../Relu-build && pwd)
shopt -s nullglob
packages=("$build_dir"/custom_opp_*.run)
install_dir="$build_dir/installed"
if (( ${#packages[@]} == 1 )); then
    mkdir -p "$install_dir" && bash "${packages[0]}" --install-path="$install_dir"
else
    printf '%s\n' '请选择当前系统架构对应的单个算子安装包。' >&2
fi
```

如果保留了多个安装包，请选用当前系统架构对应的文件。安装路径下的 `vendors/course_relu` 是本工程的算子包目录。

## 验证方法

部署后执行以下命令。最后一个参数为设备 ID，省略时使用 `0`。

```bash
bash scripts/verify.sh "$install_dir/vendors/course_relu" 0
```

脚本将本工程算子包路径置于 `ASCEND_CUSTOM_OPP_PATH` 首位，从该包的 `libcust_opapi.so` 加载 `aclnnReluGetWorkspaceSize` 和 `aclnnRelu`，并将 NPU 输出与 CPU 参考结果逐元素比较。用例覆盖空张量、单元素、32 字节对齐、非对齐尾部和多核分块，同时检查输出末尾的保护区。各组通过时打印 `PASS`，失败时打印 `FAIL` 并返回非零退出码。

构建和验证命令供部署环境使用。本次交付仅生成工程文件，未编译或执行验证。

## 参考文档

- [CANN 9.0 Ascend C 算子工程编译](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00035.html)
- [Ascend C DataCopyPad 接口](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0265.html)
