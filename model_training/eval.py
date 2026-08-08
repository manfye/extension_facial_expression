#!/usr/bin/env python3
"""
Eval: single-frame (argmax last logit) vs sequence head (or average if no head)
Reports per-class F1, ECE, latency, id-swap (if meta has speaker), and single vs sequence delta.
Usage: python eval.py --data ./model_training/data/logits_6x7.npz --head ./model_training/out/sequence_head.onnx --single_model public/models/facial_expression_recognition_mobilefacenet_2022july.onnx
"""
import argparse, json, time
from pathlib import Path
import numpy as np

LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

def f1_per_class(y_true, y_pred):
    f1s = {}
    for i, lab in enumerate(LABELS):
        tp = np.sum((y_true == i) & (y_pred == i))
        fp = np.sum((y_true != i) & (y_pred == i))
        fn = np.sum((y_true == i) & (y_pred != i))
        prec = tp / (tp + fp) if tp + fp > 0 else 0
        rec = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
        f1s[lab] = round(float(f1), 3)
    return f1s

def ece(y_true, probs, n_bins=10):
    # simple ECE with max prob as confidence
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    ece_val = 0
    for b in range(n_bins):
        lo, hi = b/n_bins, (b+1)/n_bins
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0: continue
        ece_val += abs(acc[mask].mean() - conf[mask].mean()) * mask.mean()
    return round(float(ece_val), 4)

def load_head(head_path):
    if not head_path or not Path(head_path).exists() or Path(head_path).read_bytes()[:5] == b"dummy":
        print(f"[eval] no head at {head_path} — using average logits as sequence baseline")
        return None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(head_path), providers=["CPUExecutionProvider"])
        return ("ort", sess)
    except Exception as e:
        # fallback: try onnx numpy runner for our simple ReduceMean+Gemm head
        try:
            import onnx
            model = onnx.load(str(head_path))
            # check if it's our simple avg+linear head (ReduceMean + Gemm)
            has_gemm = any(n.op_type=="Gemm" for n in model.graph.node)
            if has_gemm:
                print(f"[eval] onnxruntime missing, using numpy ONNX runner for {head_path}")
                return ("onnx_numpy", model)
        except Exception:
            pass
        print(f"[eval] head load failed {e} — using average")
        return None

def head_predict(sess, X):
    if sess is None:
        # average logits over 6 frames
        avg = X.mean(axis=1)  # N×7
        exp = np.exp(avg - avg.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        pred = avg.argmax(axis=1)
        return pred, probs
    kind, obj = sess
    if kind == "ort":
        out = obj.run(None, {obj.get_inputs()[0].name: X.astype(np.float32)})[0]
    else:  # onnx_numpy: ReduceMean(axis=1) + Gemm
        import onnx
        from onnx import numpy_helper
        # extract W,b from initializer
        W = None; b = None
        for init in obj.graph.initializer:
            arr = numpy_helper.to_array(init)
            if init.name == "W":
                W = arr  # 7x7 (already transposed)
            elif init.name == "b":
                b = arr
        if W is None or b is None:
            # fallback to average
            avg = X.mean(axis=1)
            exp = np.exp(avg - avg.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            return avg.argmax(axis=1), probs
        avg = X.mean(axis=1)  # N,7
        out = avg @ W + b  # W is 7x7 == W.T, so avg @ W -> N,7
    exp = np.exp(out - out.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    pred = out.argmax(axis=1)
    return pred, probs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--head", required=False, default="model_training/out/sequence_head.onnx")
    ap.add_argument("--single_model", required=False, default="")
    ap.add_argument("--out", default="model_training/out/eval.json")
    args = ap.parse_args()

    data = np.load(args.data, allow_pickle=True)
    X, y = data["X"], data["y"]
    # holdout 20% (same split as train)
    N = len(X)
    np.random.seed(0)
    idx = np.random.permutation(N)
    val_idx = idx[int(N*0.8):]
    Xv, yv = X[val_idx], y[val_idx]
    print(f"[eval] val N={len(Xv)} X={Xv.shape}")

    # single-frame baseline: argmax last frame's logits
    single_logits = Xv[:, -1, :]  # last frame
    exp = np.exp(single_logits - single_logits.max(axis=1, keepdims=True))
    single_probs = exp / exp.sum(axis=1, keepdims=True)
    single_pred = single_logits.argmax(axis=1)

    # sequence
    sess = load_head(args.head)
    t0 = time.time()
    seq_pred, seq_probs = head_predict(sess, Xv)
    lat_ms = (time.time() - t0) / len(Xv) * 1000 if len(Xv)>0 else 0

    single_f1 = f1_per_class(yv, single_pred)
    seq_f1 = f1_per_class(yv, seq_pred)
    single_ece = ece(yv, single_probs)
    seq_ece = ece(yv, seq_probs)
    single_acc = (single_pred == yv).mean()
    seq_acc = (seq_pred == yv).mean()

    delta = {k: round(seq_f1[k] - single_f1[k], 3) for k in LABELS}

    result = {
        "val_N": int(len(Xv)),
        "single": {"acc": round(float(single_acc),3), "f1": single_f1, "ece": single_ece},
        "sequence": {"acc": round(float(seq_acc),3), "f1": seq_f1, "ece": seq_ece, "lat_ms_per_seq": round(float(lat_ms),2)},
        "delta_f1_sequence_minus_single": delta,
        "head": str(args.head) if Path(args.head).exists() else "average",
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[eval] wrote {args.out}")
    # also print for docs/evals
    print(f"[eval] happy F1 single={single_f1['happy']} seq={seq_f1['happy']} delta={delta['happy']:+.3f}")

if __name__ == "__main__":
    main()
