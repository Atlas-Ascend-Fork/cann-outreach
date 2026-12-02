# add_custom 算子工程（Ascend C）

基于 Ascend C 的逐元素加法自定义算子：`z = x + y`

- shape：2 维 `[N2, N1]`，host 侧按展平总量 `N2*N1` 分核
- dtype：float16
- Format：ND
- 算子类型：`AddCustom`，核函数名 `add_custom`

## 目录结构

```
add_custom/
├── CMakeLists.txt
├── build.sh
├── README.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── add_custom.cpp
│   └── add_custom_tiling.h
├── op_kernel/
│   ├── CMakeLists.txt
│   └── add_custom.cpp
└── scripts/
    ├── run_test.sh
    └── test_add_custom.py
```

## 编译（Linux + CANN）

```bash
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash
bash build.sh Ascend910B1
```

## 测试

```bash
python scripts/test_add_custom.py
```
