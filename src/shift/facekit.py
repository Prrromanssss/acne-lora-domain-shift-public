import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = "model/"
THR = 0.67

det = ort.InferenceSession(MODEL_DIR + "simplified_facedetector_v2_20241007_2200.onnx")
enc = ort.InferenceSession(MODEL_DIR + "simplified_encoder0_v1_20241202_0732.onnx")
dec = ort.InferenceSession(MODEL_DIR + "simplified_decoder0_segment_v1_20241202_0732.onnx")


def detect_face(img):
    """Square box of the largest face [x0, y0, x1, y1] or None."""
    scores, bboxes, _ = det.run(["scores", "bboxes", "kpss"], {"input": img})
    ok = [i for i in range(len(scores)) if scores[i] > THR / 2]
    if not ok:
        return None

    i = max(ok, key=lambda k: (bboxes[k][2] - bboxes[k][0]) * (bboxes[k][3] - bboxes[k][1]))
    x0, y0, x1, y1 = bboxes[i]
    w, h = x1 - x0, y1 - y0
    side = max(w, h)
    x0 = x0 - (side - w) // 2
    y0 = y0 - (side - h) // 2
    return [int(x0), int(y0), int(x0 + side), int(y0 + side)]


def skin_mask(img):
    """Facial skin mask (classes 1 and 5) at the size of img."""
    h, w = img.shape[:2]
    x = np.array(Image.fromarray(img).resize([224, 224], Image.BILINEAR)).astype(np.float32) / 255
    x = x.transpose(2, 0, 1)[None]

    feats = enc.run(["x2", "x3", "x4", "x5", "x6"], {"input": x})
    seg = dec.run(["segment"], dict(zip(["x2", "x3", "x4", "x5", "x6"], feats)))[0][0]
    cls = np.argmax(seg, axis=0)

    m = ((cls == 1) | (cls == 5)).astype(np.uint8) * 255
    return np.array(Image.fromarray(m).resize([w, h], Image.NEAREST)) > 0
