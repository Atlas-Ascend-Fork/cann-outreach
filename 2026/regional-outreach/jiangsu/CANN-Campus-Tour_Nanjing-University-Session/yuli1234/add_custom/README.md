# add_custom 算子逐元素加法

对输入张量 x、y 执行逐元素加法，输出 z = x + y。

## 算子规格

| 属性 | 值 |
|---|---|
| 算子名称 | add_custom |
| 输入 | x、y（float16，ND） |
| 输出 | z（float16，ND） |
| Shape | 2 维 [N2, N1] |
| 数学公式 | z = x + y |
| 默认芯片 | ascend910b |

## 目录结构

```
add_custom/
├── CMakeLists.txt            # 顶层构建
├── README.md                 # 本文档
├── op_host/
│   ├── CMakeLists.txt        # host 侧构建
│   └── add_custom.cpp        # OpDef 注册、InferShape/InferDataType、TilingFunc
└── op_kernel/
    ├── CMakeLists.txt        # kernel 侧构建
    ├── add_custom.cpp        # 核函数 add_custom
    ├── add_custom_tiling.h   # AddCustomTilingData{totalLength, tileNum}
    └── tiling_key_add_custom.h  # TilingKey 模板参数（float16）
```

## 构建与部署

需先安装 CANN 软件包并 source 环境脚本：

```bash
source ${ASCEND_HOME}/latest/bin/setenv.bash
mkdir -p build && cd build
cmake .. && make
```

构建产物为 host 侧 tiling 库与 kernel 固件，按 CANN 自定义算子标准流程打包部署。
