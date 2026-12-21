#!/usr/bin/env python3
"""
generate_onnx_gcd123.py —— 生成 gcd123 算子的 ONNX 模型

功能: 使用 ONNX 构建包含 gcd123 算子的模型，用于测试算子在 ONNX 运行时
      或昇腾 AI 框架中的集成。

用法:
    python3 generate_onnx_gcd123.py [--output model.onnx]

说明:
    - 本脚本生成一个包含 gcd123 算子的 ONNX 模型
    - gcd123 算子需自定义实现（ONNX 标准库中无 GCD 算子）
    - 生成的模型可用于验证算子与 ONNX 运行时的兼容性
"""

import argparse
import sys

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    print("错误: 需要安装 onnx 库")
    print("安装命令: pip install onnx")
    sys.exit(1)


def create_gcd123_onnx_model(output_path: str):
    """
    创建包含 gcd123 算子的 ONNX 模型
    """
    # 定义输入输出节点
    # 输入: self, other（均为 float16）
    # 输出: out（float16）
    X1 = helper.make_tensor_value_info("self", TensorProto.FLOAT16, [None, None, None, None])
    X2 = helper.make_tensor_value_info("other", TensorProto.FLOAT16, [None, None, None, None])
    Y = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [None, None, None, None])

    # 定义 gcd123 算子节点
    # 注意: gcd123 为自定义算子，ONNX 标准库中无此算子
    # 需通过 custom_op_domain 指定自定义域
    gcd_node = helper.make_node(
        "Gcd123",           # 算子名称
        ["self", "other"],  # 输入列表
        ["out"],             # 输出列表
        name="gcd123_node",
        domain="custom",     # 自定义域（需与算子注册时的域一致）
    )

    # 构建计算图
    graph = helper.make_graph(
        [gcd_node],
        "gcd123_graph",
        [X1, X2],   # 输入
        [Y],        # 输出
    )

    # 构建模型
    opset_version = 17  # 使用较新的 opset 版本
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", opset_version),      # 标准域
            helper.make_opsetid("custom", 1),            # 自定义域
        ],
    )

    # 保存模型
    onnx.save(model, output_path)
    print(f"✓ ONNX 模型已保存至: {output_path}")
    print(f"  模型信息:")
    print(f"    - 算子: Gcd123 (custom domain)")
    print(f"    - 输入: self, other (float16)")
    print(f"    - 输出: out (float16)")
    print(f"    - opset 版本: {opset_version}")

    # 验证模型
    try:
        onnx.checker.check_model(model)
        print("✓ ONNX 模型验证通过")
    except Exception as e:
        print(f"警告: ONNX 模型验证失败: {e}")
        print("      可能是因为自定义算子未在 ONNX 标准库中定义")

    return model


def main():
    parser = argparse.ArgumentParser(description="生成 gcd123 算子的 ONNX 模型")
    parser.add_argument("--output", default="gcd123_model.onnx",
                        help="输出模型路径（默认 gcd123_model.onnx）")
    args = parser.parse_args()

    print("="*60)
    print("生成 gcd123 算子的 ONNX 模型")
    print("="*60)

    create_gcd123_onnx_model(args.output)

    print("\n说明:")
    print("  1. 本模型包含自定义算子 Gcd123，需在自定义域中实现")
    print("  2. 若需通过 ONNX 运行时测试，需注册自定义算子")
    print("  3. 若需在昇腾 AI 框架中使用，需将算子编译为 .om 模型")
    print("  4. 验证算子功能建议使用 scripts/verify_gcd123.py")


if __name__ == "__main__":
    main()
