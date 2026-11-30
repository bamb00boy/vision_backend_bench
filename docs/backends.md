# Backends

The engine by which the model is run is chosen with `--backend`. How each works is described here,
and how closely its results agree with YOLOX's own. Their speed and energy are in
[results.md](results.md), and their classes in [architecture.md](architecture.md#the-backends).

| Backend | Engine | Run on | Model |
|---|---|---|---|
| `ort-cpu` (default) | ONNX Runtime | the CPU | ONNX |
| `ort-coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML, through ONNX Runtime | the CPU, the GPU, the Neural Engine, or Core ML's choice | ONNX |
| `coreml-cpu`, `-gpu`, `-ane`, `-all` | Core ML itself | the same | Core ML, made from the ONNX model |
| `mpsgraph` | Apple's MPSGraph | the GPU | ONNX |
| `mlx-gpu`, `mlx-cpu` | Apple's MLX | the GPU, the CPU | ONNX |

- All but `ort-cpu` are built with the Apple layer (`-DVBB_APPLE=ON`, the default on macOS).
- The ONNX file is the one from `scripts/get_models.sh`.

## Core ML, through ONNX Runtime

- **Conversion.** The ONNX model is converted for Core ML by ONNX Runtime's Core ML execution
  provider, when it's loaded. How much of it is taken by Core ML is printed by vbb: 361 of the 362
  nodes for the CPU and the GPU, and 359 for the Neural Engine.
- **Format.** Core ML programs are made by ONNX Runtime in 32-bit floats, which can't be run by the
  Neural Engine (Core ML falls back to the CPU for them). So the older NeuralNetwork format, which is
  run in 16-bit floats, is used for `-ane` and `-all`.
- **No spinning.** ONNX Runtime's worker threads, which are left with little to do while the model is
  run by Core ML, were found to spin as they waited, each on a core of its own. They're made to wait
  without spinning for these backends, by which the inference on the Neural Engine was brought from
  8.4 ms to about 5 ms, and vbb's CPU energy per frame was almost halved (see
  [results.md](results.md#onnx-runtimes-spinning-threads)).

## Core ML itself

- **Implementation.** Written in Objective-C++, in
  [coreml_backend.mm](../src/backends/coreml_backend.mm).
- **Models.** Made once from the ONNX model, with coremltools, by
  [scripts/export_coreml.py](../scripts/export_coreml.py):

  | File in `models/` | Format |
  |---|---|
  | `yolox_nano_fp32.mlpackage` | ML Program (Core ML's current format), 32-bit floats |
  | `yolox_nano_fp16.mlpackage` | ML Program, 16-bit floats |
  | `yolox_nano_nn.mlmodel` | NeuralNetwork (the older format) |
  | `yolox_nano_fp16_ane.mlpackage` | the 16-bit ML Program, rewritten for the Neural Engine |
  | `yolox_nano_nn_ane.mlmodel` | the NeuralNetwork model, rewritten for the Neural Engine |

- **Rewritten models.** Two parts of YOLOX are left to the CPU by the Neural Engine: the slices of its
  first layer, Focus, and its two larger max-pools. In the rewritten models they're written as
  operations that it runs: one 6×6 convolution of stride 2, and chains of 5×5 max-pools. The same
  numbers are computed, and the model was run on the Neural Engine 2 to 3 times as fast, for a third
  to a fifth of the energy (see [results.md](results.md#the-neural-engines-fallback)).
- **Compute plan.** Where Core ML plans to run each operation is printed by vbb, such as "Core ML
  plans its 367 layers for the Neural Engine (359), the CPU (8)".
- **Python.** coremltools and onnx are needed by the script (coremltools 9.0 and onnx 1.23.2 were
  used).

```bash
python scripts/export_coreml.py
./build/release/apps/vbb --video samples/clip_1080p.mp4 --model models/yolox_nano_nn_ane.mlmodel \
  --backend coreml-ane --loop
```

## MPSGraph and MLX

ONNX models can't be read by MPSGraph or MLX, so for these backends:

- the ONNX file is read by vbb's own reader ([onnx_model.cpp](../src/onnx_model.cpp)), without the
  ONNX or protobuf libraries;
- what each node asks for is worked out once for both engines, with ONNX's rules applied
  ([onnx_ops.cpp](../src/onnx_ops.cpp), which is tested on every platform);
- each node is carried out with the engine's own operations;
- only the operations found in YOLOX's models are supported (Conv, Sigmoid, Mul, Add, Concat, MaxPool,
  Resize, Slice, Reshape and Transpose), and a model with any other is refused when it's loaded.

**MPSGraph**

- The graph is built in ONNX's own NCHW layout, and compiled into one executable when the model is
  loaded. It's called from Objective-C++.
- At MPSGraph's default optimisation level, parts of a graph may be placed on the Neural Engine or the
  CPU by MPSGraph itself; with the level at which that's left out (`MPSGraphOptimizationLevel0`), the
  same times were measured.

**MLX**

- The whole graph is compiled into one function, for which GPU kernels are made on the very first run
  (about 5 s). Later runs were found to be started in under 0.1 s.
- MLX is taken from Apple's `mlx-metal` package on PyPI, in which its Metal kernels are compiled in
  advance, so no Metal compiler is needed.

## Correctness

vbb's results are compared with those of YOLOX's own Python code, stage by stage, on one frame of the
test video (the golden frame).

```bash
python scripts/make_golden.py   # the reference files -> models/golden/
ctest --preset release
```

- The reference files are made once, with Python, numpy, opencv-python, onnxruntime, torch and
  torchvision. Until they exist, the golden tests are skipped.

**`ort-cpu`**, with the same OpenCV (4.14.0) and ONNX Runtime (1.32.0) on both sides: every stage was
found to be identical to YOLOX's, bit for bit.

- the 416×416 input made from the frame
- the model's raw output
- the decoding of all 3549 of its rows
- the 10 boxes that are kept

**The other backends in 32-bit floats**: YOLOX's 10 boxes were found, with the same scores to four
decimals, and no raw output differed by 0.0002 or more.

| Engine | Largest difference in a raw output |
|---|---:|
| MLX, on the CPU and the GPU | 0.000076 |
| MPSGraph | 0.000151 |
| Core ML itself, on the CPU and the GPU | 0.000186 |
| Core ML through ONNX Runtime, on the CPU and the GPU | 0.000197 |

**The backends in 16-bit floats**: the raw outputs differ by more, so the boxes are compared. YOLOX's
10 boxes were all found in each case.

| Backend | Model | Largest difference in a raw output | Least overlap with YOLOX's boxes | Largest difference in a score |
|---|---|---:|---:|---:|
| `coreml-gpu` | ML Program, 16-bit | 0.638 | 0.9968 | 0.0034 |
| `coreml-gpu` | NeuralNetwork | 0.821 | 0.9936 | 0.0147 |
| `ort-coreml-ane`, `ort-coreml-all` | ONNX, as a NeuralNetwork | 0.575 | 0.9923 | 0.0096 |
| `coreml-ane`, `coreml-all` | NeuralNetwork | 0.575 | 0.9923 | 0.0096 |
| `coreml-ane`, `coreml-all` | NeuralNetwork, rewritten | 0.575 | 0.9923 | 0.0096 |
| `coreml-ane`, `coreml-all` | ML Program, 16-bit | 2.595 | 0.7509 | 0.0631 |
| `coreml-ane`, `coreml-all` | ML Program, 16-bit, rewritten | 2.595 | 0.7509 | 0.0631 |

- For the models rewritten for the Neural Engine, the same figures were found as for the models from
  which they were made.
- With the NeuralNetwork format on the Neural Engine, one more box was kept, with a score of 0.3002,
  only just above the threshold of 0.3, where YOLOX's own score for it fell just below.
- There, the same output was found through ONNX Runtime and from the model made by vbb's script, bit
  for bit, as it was on the GPU with the ML Program in 32-bit floats.
- With the ML Program in 16-bit floats, the results on the Neural Engine were found to be far less
  close, and looser tolerances are used for them in the tests. Neither the deployment target, nor the
  way the SiLU activations and the max-pooling were written, was found to make a difference there:
  only the format did.
