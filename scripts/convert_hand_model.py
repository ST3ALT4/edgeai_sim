"""Rewrite an ONNX model so that OpenCV 4.6 can load it.

OpenCV 4.6 is the last release for Python 3.6. It expects the limits of Clip
and the axes of Squeeze as attributes, but newer models pass them as constant
inputs. It also mishandles Gemm weights stored with transB=0. Neither rewrite
changes the model's results. This is a one-off tool: its output is committed as
networks/handpose_mediapipe_2023feb_cv46.onnx, so the app does not need `onnx`.

    pip install onnx
    python convert_hand_model.py handpose_estimation_mediapipe_2023feb.onnx out.onnx

The original model comes from OpenCV Zoo (Apache 2.0):
https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe
"""

import sys

import onnx
from onnx import helper, numpy_helper


def main(source, target):
    model = onnx.load(source)
    constants = {i.name: i for i in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Clip" and len(node.input) == 3:
            low, high = (float(numpy_helper.to_array(constants[name])) for name in node.input[1:])
            del node.input[1:]
            node.attribute.extend([helper.make_attribute("min", low),
                                   helper.make_attribute("max", high)])
        elif node.op_type == "Squeeze" and len(node.input) == 2:
            axes = numpy_helper.to_array(constants[node.input[1]]).tolist()
            del node.input[1:]
            node.attribute.append(helper.make_attribute("axes", axes))
        elif node.op_type == "Gemm":
            attributes = {a.name: a for a in node.attribute}
            if "transB" in attributes and attributes["transB"].i == 1:
                continue
            if "transB" in attributes:
                node.attribute.remove(attributes["transB"])
            weights = numpy_helper.to_array(constants[node.input[1]]).T.copy()
            node.input[1] += "_transposed"
            model.graph.initializer.append(numpy_helper.from_array(weights, node.input[1]))
            node.attribute.append(helper.make_attribute("transB", 1))
    # Drop constants that nothing refers to any more.
    used = {name for node in model.graph.node for name in node.input}
    for constant in constants.values():
        if constant.name not in used:
            model.graph.initializer.remove(constant)
    onnx.save(model, target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
