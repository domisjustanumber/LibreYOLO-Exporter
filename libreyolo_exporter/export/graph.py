"""Small tools for an ONNX file."""

from pathlib import Path

HALF_LIMIT = 65504.0  # the largest number of fp16


def clean(path: Path, output_shape) -> None:
    """Remove what the exporter of torch writes for a developer, and state the shape of the output.

    Those texts can hold the path of a folder of the user. The exporter of torch gives no output shape for the sizes that
    pad in the first block, and a reader of the file needs it.
    """
    import onnx

    model = onnx.load(path)
    model.doc_string = model.graph.doc_string = ""
    del model.metadata_props[:]
    # The batch conversion changes the shapes of the file, and these entries would then be wrong.
    del model.graph.value_info[:]
    for node in model.graph.node:
        node.doc_string = ""
        del node.metadata_props[:]
    (output,) = model.graph.output
    output.CopyFrom(onnx.helper.make_tensor_value_info(output.name, output.type.tensor_type.elem_type, output_shape))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def largest_value(fp32: Path, images) -> float:
    """The largest number inside the network for these images, without the sign.

    ONNX Runtime calculates much of an fp16 file in float32 on the CPU, so a comparison there does not find a number that
    is too large for fp16. This reads each float32 result and each weight of the fp32 file. A NaN gives a NaN.
    """
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.shape_inference.infer_shapes(onnx.load(fp32))
    floats = [v.name for v in model.graph.value_info if v.type.tensor_type.elem_type == TensorProto.FLOAT]
    peaks = []
    for number, name in enumerate(floats):
        small = f"abs_{number}"
        model.graph.node.append(helper.make_node("Abs", [name], [small]))
        # ReduceMax can drop a NaN on the CPU, and ReduceSum keeps it.
        for kind in ("Max", "Sum"):
            peaks.append(f"{kind}_{number}")
            model.graph.node.append(helper.make_node(f"Reduce{kind}", [small], peaks[-1:], keepdims=0))
    del model.graph.output[:]
    model.graph.output.extend(helper.make_tensor_value_info(peak, TensorProto.FLOAT, []) for peak in peaks)
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    (graph_input,) = session.get_inputs()
    found = np.array(session.run(None, {graph_input.name: images}), np.float64)
    weights = [np.abs(numpy_helper.to_array(t)).max() for t in model.graph.initializer if t.data_type == TensorProto.FLOAT and 0 not in t.dims]
    return float("nan") if np.isnan(found).any() else float(np.max([*found[::2], *weights]))


def ends(path: Path) -> tuple[list[int], list[int]]:
    """The shapes of the input and of the output. A dim with no number has the value 0."""
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    (graph_input,), (graph_output,) = graph.input, graph.output
    return tuple([dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in (graph_input, graph_output))
