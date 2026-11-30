#!/usr/bin/env python3
"""The Core ML models run by vbb's coreml-* backends are made here from models/yolox_nano.onnx, the
same file as is run by every other backend.

    python scripts/export_coreml.py

Each node of the ONNX graph is turned into the matching operation of MIL, Core ML's model language,
with coremltools, and the program is saved in five ways:
  models/yolox_nano_fp32.mlpackage      an ML Program, Core ML's current format, in 32-bit floats
  models/yolox_nano_fp16.mlpackage      an ML Program in 16-bit floats, which can be run by the
                                        Neural Engine
  models/yolox_nano_nn.mlmodel          the older NeuralNetwork format, which is run by Core ML in
                                        32-bit floats on the CPU and in 16-bit floats on the GPU and
                                        the Neural Engine
  models/yolox_nano_fp16_ane.mlpackage  the 16-bit ML Program, rewritten for the Neural Engine
  models/yolox_nano_nn_ane.mlmodel      the NeuralNetwork model, rewritten for the Neural Engine
In the two "_ane" models, the two parts of YOLOX that are left to the CPU by the Neural Engine are
written as equivalent operations that it runs: the Focus layer and the convolution after it become
one 6x6 convolution of stride 2, and each 9x9 and 13x13 max-pool becomes a chain of 5x5 ones. The
same numbers are computed, apart from the rounding of the 16-bit floats.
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


def focus_as_conv(graph, weights, image, dims):
    """YOLOX's first layer, "Focus", with the convolution after it, as one convolution. Its 8
    Slices take every second pixel of the input, from 4 starting points, and its Concat joins the 4
    results into 12 channels, to which a 3x3 convolution with stride 1 is applied. That is the same
    as a 6x6 convolution with stride 2 and a padding of 2 on the input itself, with the weights
    rearranged (as in YOLOv5's later first layer), which the Neural Engine runs whole, where it
    leaves the slices to the CPU. Returned are the outputs of the nodes replaced, and the
    convolution's output with its new weights and bias; or None, for a graph without such a layer.
    """
    producer = {o: n for n in graph.node for o in n.output}
    readers = {}
    for n in graph.node:
        for name in n.input:
            readers.setdefault(name, []).append(n)
    for concat in graph.node:
        if concat.op_type != "Concat" or len(concat.input) != 4 or attributes(concat).get("axis") != 1:
            continue
        replaced, offsets = {concat.output[0]}, []
        for name in concat.input:
            start = {}  # the start of the slice along each axis: 0 or 1
            for _ in range(2):
                s = producer.get(name)
                if s is None or s.op_type != "Slice" or len(s.input) < 5:
                    break
                axes, starts = weights[s.input[3]].tolist(), weights[s.input[1]].tolist()
                ends, steps = weights[s.input[2]].tolist(), weights[s.input[4]].tolist()
                if len(axes) != 1 or axes[0] not in (2, 3) or steps != [2] or starts[0] not in (0, 1) \
                        or clamp(ends[0], dims[axes[0]]) != dims[axes[0]]:
                    break
                start[axes[0]] = starts[0]
                replaced.add(s.output[0])
                name = s.input[0]
            if name != image or set(start) != {2, 3}:
                break
            offsets.append((start[2], start[3]))
        if sorted(offsets) != [(0, 0), (0, 1), (1, 0), (1, 1)]:
            continue
        users = readers.get(concat.output[0], [])
        if len(users) != 1 or users[0].op_type != "Conv":
            continue
        conv, a = users[0], attributes(users[0])
        w3 = weights[conv.input[1]]
        if w3.shape[1:] != (12, 3, 3) or a.get("strides", [1, 1]) != [1, 1] or \
                a.get("pads", [0, 0, 0, 0]) != [1, 1, 1, 1] or a.get("group", 1) != 1 or \
                a.get("dilations", [1, 1]) != [1, 1]:
            continue
        # Channel c of the 4 x 3 channels' block k, at (u, v) of the 3x3 kernel, becomes channel c at
        # (2u + row offset, 2v + column offset) of the 6x6 kernel.
        w6 = np.zeros((w3.shape[0], 3, 6, 6), dtype=np.float32)
        for k, (di, dj) in enumerate(offsets):
            for c in range(3):
                w6[:, c, di::2, dj::2] = w3[:, 3 * k + c, :, :]
        bias = weights[conv.input[2]].astype(np.float32) if len(conv.input) > 2 and conv.input[2] \
            else None
        return {"replaced": replaced, "output": conv.output[0], "weight": w6, "bias": bias}
    return None


def pool_chain_length(a):
    """For a max-pool with a window of 4m + 1 (more than 5), a stride of 1 and the padding that keeps
    the size, m: the number of 5x5 max-pools in a row that give the very same result, since the
    maximum over a 9x9 window is the maximum of the 5x5 maxima around its centre's 5x5 neighbours (as
    in YOLOv5's SPPF). The Neural Engine runs 5x5 max-pools, but leaves the larger ones to the CPU.
    Otherwise 0."""
    kernel = a.get("kernel_shape", [])
    if len(kernel) != 2 or kernel[0] != kernel[1] or kernel[0] < 5 or (kernel[0] - 1) % 4 != 0:
        return 0
    half = (kernel[0] - 1) // 2
    if a.get("strides", [1, 1]) != [1, 1] or a.get("pads", [0, 0, 0, 0]) != [half] * 4 or \
            a.get("ceil_mode", 0) or any(d != 1 for d in a.get("dilations", [1, 1])):
        return 0
    return (kernel[0] - 1) // 4


def build_program(model, opset, for_ane=False):
    """The MIL program of the ONNX graph, for a fixed input shape, in the operation set `opset` (the
    newest one by default). With `for_ane`, two parts that the Neural Engine leaves to the CPU are
    rewritten into equivalent operations that it runs (see focus_as_conv and pool_chain_length)."""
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
    focus = focus_as_conv(graph, weights, inputs[0].name, shape) if for_ane else None
    if for_ane and focus is None:
        fail("the model's first layer isn't YOLOX's Focus layer, so it can't be rewritten")

    @mb.program(input_specs=[mb.TensorSpec(shape=shape)], opset_version=opset)
    def program(images):
        values = {inputs[0].name: images}
        chains = {}  # (input, length): the result of that many 5x5 max-pools in a row

        def value(name):
            if name in values:
                return values[name]
            if name in weights:
                return weights[name].astype(np.float32)
            fail(f"the value {name} is neither computed nor a weight")

        for n in graph.node:
            op, a, out = n.op_type, attributes(n), n.output[0]
            named = {"name": "output"} if out == output_name else {}
            if out in silu_sigmoids or (focus and out in focus["replaced"]):
                continue  # computed by the silu below, or replaced by the convolution
            if focus and out == focus["output"]:
                y = mb.conv(x=images, weight=focus["weight"], bias=focus["bias"], strides=[2, 2],
                            pad_type="custom", pad=[2, 2, 2, 2], **named)
            elif op == "MaxPool" and for_ane and pool_chain_length(a):
                for length in range(1, pool_chain_length(a) + 1):
                    if (n.input[0], length) not in chains:
                        before = value(n.input[0]) if length == 1 else chains[(n.input[0], length - 1)]
                        chains[(n.input[0], length)] = mb.max_pool(
                            x=before, kernel_sizes=[5, 5], strides=[1, 1], pad_type="custom",
                            pad=[2, 2, 2, 2])
                y = chains[(n.input[0], pool_chain_length(a))]
            elif op == "Mul" and out in silu_muls:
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
    # The two "_ane" models are rewritten so that the Neural Engine runs all of the network (see
    # build_program's for_ane).
    variants = (
        ("yolox_nano_fp32.mlpackage", "mlprogram", ct.precision.FLOAT32, "ML Program, 32-bit floats",
         ct.target.macOS15, ct.target.macOS15, False),
        ("yolox_nano_fp16.mlpackage", "mlprogram", ct.precision.FLOAT16, "ML Program, 16-bit floats",
         ct.target.macOS15, ct.target.macOS15, False),
        ("yolox_nano_nn.mlmodel", "neuralnetwork", None, "NeuralNetwork format", None,
         ct.target.macOS11, False),
        ("yolox_nano_fp16_ane.mlpackage", "mlprogram", ct.precision.FLOAT16,
         "ML Program, 16-bit floats, rewritten for the Neural Engine", ct.target.macOS15,
         ct.target.macOS15, True),
        ("yolox_nano_nn_ane.mlmodel", "neuralnetwork", None,
         "NeuralNetwork format, rewritten for the Neural Engine", None, ct.target.macOS11, True),
    )
    for file, format_, precision, description, opset, target, for_ane in variants:
        # The program is built again for each conversion, as it's changed by coremltools' passes.
        options = {"compute_precision": precision} if precision is not None else {}
        mlmodel = ct.convert(build_program(model, opset, for_ane), convert_to=format_,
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
