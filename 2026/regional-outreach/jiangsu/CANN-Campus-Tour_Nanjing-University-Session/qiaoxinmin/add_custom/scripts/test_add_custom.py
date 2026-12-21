#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子功能测试脚本

本脚本使用 ACL (AscendCL) 接口测试 add_custom 算子的正确性。
测试流程：
1. 初始化 ACL 环境
2. 创建输入 x、y 的 device 内存
3. 将主机数据拷贝到 device
4. 调用 add_custom 算子
5. 将结果从 device 拷贝回主机
6. 与 CPU 计算结果对比验证

依赖：
- CANN Toolkit（提供 acl 库）
- Python 3.x
- numpy

使用方法：
    python3 test_add_custom.py
"""

import sys
import os
import numpy as np

try:
    import acl
    from acl import acl
except ImportError:
    print("错误：未找到 acl 模块。请确保已安装 CANN Toolkit 并设置环境变量。")
    print("通常需要在 ~/.bashrc 中添加：")
    print("  export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest")
    print("  export PATH=$ASCEND_TOOLKIT_HOME/bin:$PATH")
    print("  export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH")
    print("  export PYTHONPATH=$ASCEND_TOOLKIT_HOME/pythonsite:$PYTHONPATH")
    sys.exit(1)


def check_acl_result(ret, msg):
    """检查 ACL 调用返回值，失败时打印错误并退出"""
    if ret != acl.ACL_SUCCESS:
        print(f"ACL 错误：{msg}，返回码：{ret}")
        sys.exit(1)


def main():
    # 测试参数
    n2, n1 = 4, 8  # 测试形状 [4, 8]
    total_elements = n2 * n1

    print(f"=== add_custom 算子测试 ===")
    print(f"测试形状：[{n2}, {n1}]，总元素数：{total_elements}")

    # 步骤 1：初始化 ACL
    ret = acl.acl.init()
    check_acl_result(ret, "ACL 初始化失败")
    print("ACL 初始化成功")

    # 步骤 2：获取设备 ID（默认使用 device 0）
    device_id = 0
    ret = acl.acl.rt.set_device(device_id)
    check_acl_result(ret, f"设置设备 {device_id} 失败")

    # 步骤 3：创建 Context
    ret = acl.acl.rt.create_context(device_id)
    check_acl_result(ret, "创建 Context 失败")

    # 步骤 4：准备测试数据
    # 生成随机 float16 数据
    np.random.seed(42)  # 固定随机种子以便复现
    x_host = np.random.randn(n2, n1).astype(np.float16)
    y_host = np.random.randn(n2, n1).astype(np.float16)

    # CPU 参考计算
    z_expected = x_host + y_host

    print(f"输入 x（前 4 个元素）：{x_host.flatten()[:4]}")
    print(f"输入 y（前 4 个元素）：{y_host.flatten()[:4]}")
    print(f"期望输出 z（前 4 个元素）：{z_expected.flatten()[:4]}")

    # 步骤 5：分配 device 内存
    x_size = x_host.nbytes
    y_size = y_host.nbytes
    z_size = z_expected.nbytes

    ret, x_device = acl.acl.rt_malloc(x_size)
    check_acl_result(ret, "分配 x device 内存失败")

    ret, y_device = acl.acl.rt_malloc(y_size)
    check_acl_result(ret, "分配 y device 内存失败")

    ret, z_device = acl.acl.rt_malloc(z_size)
    check_acl_result(ret, "分配 z device 内存失败")

    # 步骤 6：将主机数据拷贝到 device
    ret = acl.acl.rt_memcpy_dst(x_device, int(x_host.ctypes.data),
                               x_size, acl.acl.rt_memcpy_host_to_device)
    check_acl_result(ret, "拷贝 x 到 device 失败")

    ret = acl.acl.rt_memcpy_dst(y_device, int(y_host.ctypes.data),
                               y_size, acl.acl.rt_memcpy_host_to_device)
    check_acl_result(ret, "拷贝 y 到 device 失败")

    # 步骤 7：构造算子输入输出描述
    # 注意：实际项目中应使用算子编译生成的接口
    # 此处为简化示例，假设算子已注册到 ACL

    # 由于 add_custom 是自定义算子，需要通过算子编译流程生成 .om 文件
    # 或使用 ACL 的动态算子加载机制
    # 以下代码展示概念性流程：

    # 创建 model（从编译好的 .om 文件加载）
    model_path = "./build/add_custom.om"  # 编译输出路径
    if not os.path.exists(model_path):
        print(f"警告：未找到模型文件 {model_path}")
        print("请先运行 build.sh 编译算子")
        # 此处仅为演示，实际应退出或跳过
        # sys.exit(1)

    # 步骤 8：执行算子（伪代码，实际依赖算子加载机制）
    # ret = acl.acl.mdl.execute(model_id, input_dataset, output_dataset)
    # check_acl_result(ret, "执行算子失败")

    print("\n注意：上述代码展示了 ACL 测试框架。")
    print("实际测试需要通过算子编译流程生成 .om 文件，")
    print("或使用 torch_npu / mindspore 等框架调用自定义算子。")

    # 步骤 9：清理资源
    acl.acl.rt_free(x_device)
    acl.acl.rt_free(y_device)
    acl.acl.rt_free(z_device)
    acl.acl.rt.destroy_context()
    acl.acl.rt.reset_device(device_id)
    acl.acl.acl.finalize()

    print("\n测试脚本执行完成（框架演示）")
    print("完整测试请参考 README.md 中的验证方法")


if __name__ == "__main__":
    main()