# add_custom —— 生成 ONNX 模型（用于入图/框架场景的算子验证）
#
# 算子：AddCustom(x, y) -> z，z = x + y
# 数据类型：float16；形状：2 维 [N2, N1]（可通过 --shape 指定）
import argparse
import onnx
from onnx import helper
from onnx import TensorProto


def create_model(shape):
    # AddCustom 无自定义属性
    add_node = helper.make_node(
        "AddCustom",
        inputs=["input1", "input2"],
        outputs=["output"],
        name="add",
    )

    input1_info = helper.make_tensor_value_info("input1", TensorProto.FLOAT16, list(shape))
    input2_info = helper.make_tensor_value_info("input2", TensorProto.FLOAT16, list(shape))
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT16, list(shape))

    graph = helper.make_graph(
        nodes=[add_node],
        name="custom_graph",
        inputs=[input1_info, input2_info],
        outputs=[output_info],
    )

    model = helper.make_model(graph, producer_name="onnx-example")
    model.opset_import[0].version = 11
    model.ir_version = 6
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="create add_custom.onnx")
    parser.add_argument("--shape", default="4,1024",
                        help="2 维形状 N2,N1（默认 4,1024）")
    parser.add_argument("--out", default="./add_custom.onnx",
                        help="输出 onnx 路径（默认 ./add_custom.onnx）")
    args = parser.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    assert len(shape) == 2, "add_custom 规格为 2 维形状 [N2, N1]"

    model = create_model(shape)
    print(onnx.helper.printable_graph(model.graph))
    onnx.save(model, args.out)
    print(f"saved: {args.out} (shape={shape})")
