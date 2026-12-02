# Relu AscendC 自定义算子
## 算子功能
ReLU激活函数：$y = max(x, 0)$
输入：x，float16，4维ND张量
输出：y，float16，shape与输入保持一致

## 开发环境
CANN 8.x，AscendC

## 目录说明
- op_host：Host侧算子注册、Shape推导、Tiling实现
- op_kernel：AICore核函数实现
- scripts：Python验证脚本，生成torch标准结果用于比对
- build.sh：整体构建入口
- CMakeLists.txt：host侧编译配置
- README.md：算子说明文档

## 编译命令
```bash
chmod +x build.sh
./build.sh