#!/usr/bin/env python3
"""The reference files for vbb's golden tests are made here from one frame of the test video, with
YOLOX's own preprocessing, ONNX Runtime, and YOLOX's own decoding and post-processing.

    python scripts/make_golden.py [--frame 100]

Python is used here so that the reference is independent of vbb's C++: what is checked by the
golden tests is that the results of YOLOX's own code are reproduced by vbb. Python 3
with numpy, opencv-python, onnxruntime, torch and torchvision is needed, as well as the test video
and the model (from scripts/get_samples.sh and scripts/get_models.sh).

The files are written into models/golden/, which is ignored by git:
  frame.png       the frame, stored losslessly, so that the same pixels are read on both sides
  input.bin       YOLOX's preprocessing of the frame: float32, [1, 3, 416, 416]
  output.bin      the model's raw output for input.bin, from ONNX Runtime on the CPU:
                  float32, [1, 3549, 85]
  decoded.bin     every row of output.bin decoded as by YOLOX: float32, [3549, 6], each row being
                  x1, y1, x2, y2, score, class in the coordinates of the 416x416 input
  detections.bin  the result of YOLOX's postprocess(): float32, [N, 6], laid out the same way
  golden.json     how the files were made: the frame, the thresholds and the package versions
"""
import argparse
import hashlib
import json
import pathlib
import platform
import sys

import cv2
import numpy as np
import onnxruntime
import torch
import torchvision

ROOT = pathlib.Path(__file__).resolve().parent.parent
INPUT_SIZE = (416, 416)  # (height, width), as in YOLOX
SCORE_THR = 0.3  # the defaults of vbb's PostprocessOptions, which are those of YOLOX's demos
NMS_THR = 0.45
NUM_CLASSES = 80


# ---- Copied from YOLOX (https://github.com/Megvii-BaseDetection/YOLOX), Apache License 2.0 ----
# preproc() is from yolox/data/data_augment.py, Copyright (c) Megvii, Inc. and its affiliates.
# demo_postprocess() is from yolox/utils/demo_utils.py and postprocess() from yolox/utils/boxes.py,
# Copyright (c) Megvii Inc. All rights reserved. The three are copied without changes.

def preproc(img, input_size, swap=(2, 0, 1)):
    if len(img.shape) == 3:
        padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    else:
        padded_img = np.ones(input_size, dtype=np.uint8) * 114

    r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
    resized_img = cv2.resize(
        img,
        (int(img.shape[1] * r), int(img.shape[0] * r)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.uint8)
    padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img

    padded_img = padded_img.transpose(swap)
    padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
    return padded_img, r


def demo_postprocess(outputs, img_size, p6=False):
    grids = []
    expanded_strides = []
    strides = [8, 16, 32] if not p6 else [8, 16, 32, 64]

    hsizes = [img_size[0] // stride for stride in strides]
    wsizes = [img_size[1] // stride for stride in strides]

    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))

    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)
    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides

    return outputs


def postprocess(prediction, num_classes, conf_thre=0.7, nms_thre=0.45, class_agnostic=False):
    box_corner = prediction.new(prediction.shape)
    box_corner[:, :, 0] = prediction[:, :, 0] - prediction[:, :, 2] / 2
    box_corner[:, :, 1] = prediction[:, :, 1] - prediction[:, :, 3] / 2
    box_corner[:, :, 2] = prediction[:, :, 0] + prediction[:, :, 2] / 2
    box_corner[:, :, 3] = prediction[:, :, 1] + prediction[:, :, 3] / 2
    prediction[:, :, :4] = box_corner[:, :, :4]

    output = [None for _ in range(len(prediction))]
    for i, image_pred in enumerate(prediction):

        # If none are remaining => process next image
        if not image_pred.size(0):
            continue
        # Get score and class with highest confidence
        class_conf, class_pred = torch.max(image_pred[:, 5: 5 + num_classes], 1, keepdim=True)

        conf_mask = (image_pred[:, 4] * class_conf.squeeze() >= conf_thre).squeeze()
        # Detections ordered as (x1, y1, x2, y2, obj_conf, class_conf, class_pred)
        detections = torch.cat((image_pred[:, :5], class_conf, class_pred.float()), 1)
        detections = detections[conf_mask]
        if not detections.size(0):
            continue

        if class_agnostic:
            nms_out_index = torchvision.ops.nms(
                detections[:, :4],
                detections[:, 4] * detections[:, 5],
                nms_thre,
            )
        else:
            nms_out_index = torchvision.ops.batched_nms(
                detections[:, :4],
                detections[:, 4] * detections[:, 5],
                detections[:, 6],
                nms_thre,
            )

        detections = detections[nms_out_index]
        if output[i] is None:
            output[i] = detections
        else:
            output[i] = torch.cat((output[i], detections))

    return output

# ---- End of the code copied from YOLOX ----


def read_frame(video, index):
    """Frame `index` of the video, reached by reading every frame before it rather than by seeking,
    which isn't exact with every decoder."""
    capture = cv2.VideoCapture(str(video))
    frame = None
    for _ in range(index + 1):
        ok, frame = capture.read()
        if not ok:
            sys.exit(f"make_golden: frame {index} couldn't be read from {video}")
    return frame


def main():
    parser = argparse.ArgumentParser(description="The reference files for vbb's golden tests are made.")
    parser.add_argument("--video", type=pathlib.Path, default=ROOT / "samples" / "clip_1080p.mp4")
    parser.add_argument("--model", type=pathlib.Path, default=ROOT / "models" / "yolox_nano.onnx")
    parser.add_argument("--frame", type=int, default=100, help="the frame used (default 100)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "models" / "golden")
    args = parser.parse_args()
    for path in (args.video, args.model):
        if not path.exists():
            sys.exit(f"make_golden: {path} wasn't found; it's downloaded by scripts/get_*.sh")
    args.out.mkdir(parents=True, exist_ok=True)

    # The frame is stored as a PNG, which is lossless, and read back, so that the pixels used here
    # are exactly those read from frame.png by vbb's tests, whichever decoder each side has.
    cv2.imwrite(str(args.out / "frame.png"), read_frame(args.video, args.frame))
    frame = cv2.imread(str(args.out / "frame.png"))

    padded, ratio = preproc(frame, INPUT_SIZE)
    model_input = padded[None]  # [1, 3, 416, 416]

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"]
    )
    output = session.run(None, {session.get_inputs()[0].name: model_input})[0]  # [1, 3549, 85]

    decoded = demo_postprocess(output.copy(), INPUT_SIZE)[0]  # cx, cy, w, h in input pixels
    # Every row as x1, y1, x2, y2, score, class, with the arithmetic of postprocess() in float32.
    cx, cy, w, h = decoded[:, 0], decoded[:, 1], decoded[:, 2], decoded[:, 3]
    class_conf = decoded[:, 5:].max(1)
    class_pred = decoded[:, 5:].argmax(1)
    rows = np.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, decoded[:, 4] * class_conf,
         class_pred.astype(np.float32)], 1
    ).astype(np.float32)

    kept = postprocess(torch.from_numpy(decoded[None].copy()), NUM_CLASSES, SCORE_THR, NMS_THR)[0]
    if kept is None:
        detections = np.zeros((0, 6), dtype=np.float32)
    else:
        d = kept.numpy()  # x1, y1, x2, y2, obj_conf, class_conf, class_pred
        detections = np.stack([d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4] * d[:, 5], d[:, 6]], 1)
        detections = detections.astype(np.float32)

    model_input.astype(np.float32).tofile(args.out / "input.bin")
    output.astype(np.float32).tofile(args.out / "output.bin")
    rows.tofile(args.out / "decoded.bin")
    detections.tofile(args.out / "detections.bin")
    info = {
        "video": args.video.name,
        "frame": args.frame,
        "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        "input_size": [INPUT_SIZE[1], INPUT_SIZE[0]],
        "ratio": ratio,
        "score_thr": SCORE_THR,
        "nms_thr": NMS_THR,
        "detections": int(len(detections)),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "onnxruntime": onnxruntime.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
    }
    (args.out / "golden.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"frame {args.frame} of {args.video.name}: {len(detections)} detections "
          f"(score >= {SCORE_THR}, NMS at {NMS_THR}), written to {args.out}")


if __name__ == "__main__":
    main()
