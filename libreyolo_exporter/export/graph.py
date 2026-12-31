"""Small tools for an ONNX file."""

from pathlib import Path

HALF_LIMIT = 65504.0  # the largest number of fp16


def clean(path: Path) -> None:
    """Remove what the exporter of torch writes for a developer. It can hold the path of a folder of the user."""
    import onnx

    model = onnx.load(path)
    model.doc_string = model.graph.doc_string = ""
    del model.metadata_props[:]
    # The batch conversion changes the shapes of the file, and these entries would then be wrong.
    del model.graph.value_info[:]
    for node in model.graph.node:
        node.doc_string = ""
        del node.metadata_props[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def largest_value(fp32: Path, images) -> float:
    """The largest number inside the network for these images, without the sign.

    ONNX Runtime calculates much of an fp16 file in float32 on the CPU, so a comparison there does not find a number that
    is too large for fp16. This reads each float32 result of the fp32 file.
    """
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper

    model = onnx.shape_inference.infer_shapes(onnx.load(fp32))
    floats = [v.name for v in model.graph.value_info if v.type.tensor_type.elem_type == TensorProto.FLOAT]
    peaks = []
    for number, name in enumerate(floats):
        small, peak = f"peak_{number}_abs", f"peak_{number}"
        model.graph.node.append(helper.make_node("Abs", [name], [small]))
        model.graph.node.append(helper.make_node("ReduceMax", [small], [peak], keepdims=0))
        peaks.append(peak)
    del model.graph.output[:]
    model.graph.output.extend(helper.make_tensor_value_info(peak, TensorProto.FLOAT, []) for peak in peaks)
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    (graph_input,) = session.get_inputs()
    return max(float(value) for value in session.run(None, {graph_input.name: images}))


def ends(path: Path) -> tuple[list[int], list[int]]:
    """The shapes of the input and of the output. A dim with no number has the value 0."""
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    (graph_input,), (graph_output,) = graph.input, graph.output
    return tuple([dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in (graph_input, graph_output))
