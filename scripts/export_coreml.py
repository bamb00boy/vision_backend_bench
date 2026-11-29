#!/usr/bin/env python3
"""The Core ML models run by vbb's coreml-* backends are made here from models/yolox_nano.onnx, the
same file as is run by every other backend.

    python scripts/export_coreml.py

Each node of the ONNX graph is turned into the matching operation of MIL, Core ML's model language,
with coremltools, and the program is saved in three ways:
  models/yolox_nano_fp32.mlpackage  an ML Program, Core ML's current format, in 32-bit floats
  models/yolox_nano_fp16.mlpackage  an ML Program in 16-bit floats, which can be run by the Neural
                                    Engine
  models/yolox_nano_nn.mlmodel      the older NeuralNetwork format, which is run by Core ML in
                                    32-bit floats on the CPU and in 16-bit floats on the GPU and the
                                    Neural Engine
Only the operations found in YOLOX's models are supported, as in vbb's own engines
(include/vbb/onnx_ops.hpp), and a model with any other is refused. A Sigmoid whose result is only
multiplied by its own input is written as one silu operation, as torch.nn.SiLU is written by
coremltools' own PyTorch converter. The input is called "images" and the output "output", as in the
ONNX model.

Python 3 with coremltools and onnx is needed (coremltools 9.0 and onnx 1.23.2 were used). When the
golden files exist (scripts/make_golden.py), each model is also run by Core ML on the CPU with the
golden input, and its largest difference from YOLOX's output is printed.
"""
import argparse
import hashlib
import pathlib
import sys

import coremltools as ct
import numpy as np
import onnx
from coremltools.converters.mil import Builder as mb
from onnx import numpy_helper

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUPPORTED = {"Add", "Concat", "Conv", "MaxPool", "Mul", "Reshape", "Resize", "Sigmoid", "Slice",
             "Transpose"}


def fail(message):
    sys.exit(f"export_coreml: {message}")


def attributes(node):
    values = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        values[a.name] = v.decode() if isinstance(v, bytes) else v
    return values


def silu_pairs(graph):
    """The SiLUs of the graph: {the Mul's output: the Sigmoid's input}, and the Sigmoids' outputs."""
    readers = {}
    for n in graph.node:
        for name in n.input:
            readers.setdefault(name, []).append(n)
    outputs = {o.name for o in graph.output}
    muls, sigmoids = {}, set()
    for n in graph.node:
        if n.op_type != "Sigmoid" or n.output[0] in outputs:
            continue
        users = readers.get(n.output[0], [])
        if len(users) == 1 and users[0].op_type == "Mul" and \
                sorted(users[0].input) == sorted([n.input[0], n.output[0]]):
            muls[users[0].output[0]] = n.input[0]
            sigmoids.add(n.output[0])
    return muls, sigmoids


def clamp(position, size):
    """A Slice's start or end, as in ONNX: counted from the end when negative, clamped to the axis."""
    if position < 0:
        position += size
    return min(max(position, 0), size)


def build_program(model, opset):
    """The MIL program of the ONNX graph, for a fixed input shape, in the operation set `opset` (the
    newest one by default)."""
    graph = model.graph
    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    inputs = [i for i in graph.input if i.name not in weights]
    if len(inputs) != 1:
        fail("a model with one input is needed")
    shape = tuple(d.dim_value for d in inputs[0].type.tensor_type.shape.dim)
    if len(shape) != 4 or min(shape) < 1:
        fail("an input of a fixed NCHW shape is needed")
    missing = sorted({n.op_type for n in graph.node if n.op_type not in SUPPORTED or n.domain})
    if missing:
        fail("these operations of the model aren't supported: " + ", ".join(missing))
    output_name = graph.output[0].name
    silu_muls, silu_sigmoids = silu_pairs(graph)

    @mb.program(input_specs=[mb.TensorSpec(shape=shape)], opset_version=opset)
    def program(images):
        values = {inputs[0].name: images}

        def value(name):
            if name in values:
                return values[name]
            if name in weights:
                return weights[name].astype(np.float32)
            fail(f"the value {name} is neither computed nor a weight")

        for n in graph.node:
            op, a, out = n.op_type, attributes(n), n.output[0]
            named = {"name": "output"} if out == output_name else {}
            if out in silu_sigmoids:
                continue  # it's computed by the silu below
            if op == "Mul" and out in silu_muls:
                y = mb.silu(x=values[silu_muls[out]], **named)
            elif op == "Conv":
                if a.get("auto_pad", "NOTSET") != "NOTSET":
                    fail(f"the auto_pad of {n.name} isn't supported")
                top, left, bottom, right = a.get("pads", [0, 0, 0, 0])
                y = mb.conv(x=value(n.input[0]), weight=weights[n.input[1]].astype(np.float32),
                            bias=weights[n.input[2]].astype(np.float32)
                            if len(n.input) > 2 and n.input[2] else None,
                            strides=a.get("strides", [1, 1]), dilations=a.get("dilations", [1, 1]),
                            pad_type="custom", pad=[top, bottom, left, right],
                            groups=a.get("group", 1), **named)
            elif op == "Sigmoid":
                y = mb.sigmoid(x=value(n.input[0]), **named)
            elif op in ("Mul", "Add"):
                f = mb.mul if op == "Mul" else mb.add
                y = f(x=value(n.input[0]), y=value(n.input[1]), **named)
            elif op == "Concat":
                y = mb.concat(values=[value(i) for i in n.input], axis=a["axis"], **named)
            elif op == "MaxPool":
                if a.get("ceil_mode", 0) or any(d != 1 for d in a.get("dilations", [1, 1])):
                    fail(f"the settings of {n.name} aren't supported")
                top, left, bottom, right = a.get("pads", [0, 0, 0, 0])
                y = mb.max_pool(x=value(n.input[0]), kernel_sizes=a["kernel_shape"],
                                strides=a.get("strides", [1, 1]), pad_type="custom",
                                pad=[top, bottom, left, right], **named)
            elif op == "Resize":
                scales = weights[n.input[2]]
                if (a.get("mode"), a.get("coordinate_transformation_mode"), a.get("nearest_mode")) != \
                        ("nearest", "asymmetric", "floor") or list(scales[:2]) != [1, 1] or \
                        any(s != int(s) for s in scales[2:]):
                    fail(f"the resizing of {n.name} isn't supported")
                y = mb.upsample_nearest_neighbor(x=value(n.input[0]),
                                                 scale_factor_height=int(scales[2]),
                                                 scale_factor_width=int(scales[3]), **named)
            elif op == "Slice":
                x = value(n.input[0])
                dims = list(x.shape)
                starts, ends = weights[n.input[1]].tolist(), weights[n.input[2]].tolist()
                axes = weights[n.input[3]].tolist() if len(n.input) > 3 and n.input[3] \
                    else list(range(len(starts)))
                steps = weights[n.input[4]].tolist() if len(n.input) > 4 and n.input[4] \
                    else [1] * len(starts)
                begin, end, stride = [0] * len(dims), list(dims), [1] * len(dims)
                for s, e, axis, k in zip(starts, ends, axes, steps):
                    axis %= len(dims)
                    if k < 1:
                        fail(f"the step of {n.name} isn't supported")
                    begin[axis] = clamp(s, dims[axis])
                    end[axis] = max(begin[axis], clamp(e, dims[axis]))
                    stride[axis] = k
                y = mb.slice_by_index(x=x, begin=begin, end=end, stride=stride, **named)
            elif op == "Reshape":
                x = value(n.input[0])
                to = [x.shape[i] if d == 0 else d for i, d in enumerate(weights[n.input[1]].tolist())]
                y = mb.reshape(x=x, shape=to, **named)
            else:  # Transpose
                x = value(n.input[0])
                perm = a.get("perm", list(reversed(range(len(x.shape)))))
                y = mb.transpose(x=x, perm=perm, **named)
            values[out] = y
        return values[output_name]

    return program


def main():
    parser = argparse.ArgumentParser(description="The Core ML models of vbb's coreml-* backends are made.")
    parser.add_argument("--model", type=pathlib.Path, default=ROOT / "models" / "yolox_nano.onnx")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "models")
    args = parser.parse_args()
    if not args.model.exists():
        fail(f"{args.model} wasn't found; it's downloaded by scripts/get_models.sh")
    model = onnx.load(str(args.model))
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()

    golden_in = ROOT / "models" / "golden" / "input.bin"
    golden_out = ROOT / "models" / "golden" / "output.bin"
    # The file, Core ML's format and its precision, and the newest operation set and deployment
    # target allowed for each: the NeuralNetwork format can't be made for macOS 12 or later, so it's
    # made from the base operation set, for macOS 11.
    variants = (
        ("yolox_nano_fp32.mlpackage", "mlprogram", ct.precision.FLOAT32, "ML Program, 32-bit floats",
         ct.target.macOS15, ct.target.macOS15),
        ("yolox_nano_fp16.mlpackage", "mlprogram", ct.precision.FLOAT16, "ML Program, 16-bit floats",
         ct.target.macOS15, ct.target.macOS15),
        ("yolox_nano_nn.mlmodel", "neuralnetwork", None, "NeuralNetwork format", None,
         ct.target.macOS11),
    )
    for file, format_, precision, description, opset, target in variants:
        # The program is built again for each conversion, as it's changed by coremltools' passes.
        options = {"compute_precision": precision} if precision is not None else {}
        mlmodel = ct.convert(build_program(model, opset), convert_to=format_,
                             minimum_deployment_target=target, **options)
        mlmodel.short_description = f"YOLOX-Nano, converted from {args.model.name} by vbb's scripts/export_coreml.py"
        mlmodel.license = "Apache-2.0 (YOLOX)"
        mlmodel.user_defined_metadata["vbb.format"] = description
        mlmodel.user_defined_metadata["vbb.source"] = f"{args.model.name} sha256 {digest}"
        path = args.out / file
        mlmodel.save(str(path))
        print(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: saved")

        if golden_in.exists() and golden_out.exists():
            x = np.fromfile(golden_in, dtype=np.float32).reshape(1, 3, 416, 416)
            expected = np.fromfile(golden_out, dtype=np.float32).reshape(1, 3549, 85)
            check = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
            got = check.predict({"images": x})["output"]
            print(f"  run by Core ML on the CPU: the largest difference from YOLOX's output is "
                  f"{float(np.abs(got - expected).max()):.6f}")
    print(f"coremltools {ct.__version__}, onnx {onnx.__version__}")


if __name__ == "__main__":
    main()
