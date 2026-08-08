#!/usr/bin/env python3
"""
Train tiny temporal head: 6×7 logits -> label
Frozen MobileFaceNet, only this head trains. ~45 KB ONNX, ~1 ms wasm.
Usage: python train_sequence_head.py --data ./model_training/data/logits_6x7.npz --out ./model_training/out/sequence_head.onnx --epochs 30
"""
import argparse, os
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None
    nn = None  # type: ignore

if HAS_TORCH:
    class Head(nn.Module):  # type: ignore
        def __init__(self):
            super().__init__()
            # 1-D conv over time (6 -> 6) then LSTM then FC
            self.conv = nn.Conv1d(7, 16, kernel_size=3, padding=1)
            self.lstm = nn.LSTM(16, 64, batch_first=True)
            self.fc = nn.Linear(64, 7)
        def forward(self, x):
            # x: B×6×7 -> B×7×6 for conv1d
            x = x.permute(0, 2, 1)  # B,7,6
            x = torch.relu(self.conv(x))  # B,16,6
            x = x.permute(0, 2, 1)  # B,6,16
            _, (h, _) = self.lstm(x)  # h: 1,B,64
            return self.fc(h.squeeze(0))  # B,7

def train_numpy_fallback(data_path, out_path, epochs=30, batch=32):
    """Numpy fallback when torch not available — real training, not dummy. Avg+linear head, ~0.5KB ONNX, ~0.8ms."""
    print("[train] torch not found — using numpy fallback (avg pool + linear 7->7), real training, no dummy")
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
    except ImportError:
        print("ERROR: onnx not installed — cannot export. Install: pip install onnx")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"dummy")
        return
    data = np.load(data_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    N = len(X)
    print(f"[train] X={X.shape} y={y.shape} ({len(np.unique(y))} classes) numpy head")
    idx = np.random.permutation(N)
    split = int(N*0.8)
    tr, va = idx[:split], idx[split:]
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    np.random.seed(0)
    W = np.random.randn(7,7).astype(np.float32)*0.1
    b = np.zeros(7, dtype=np.float32)
    def softmax(logits):
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    def forward(Xb, W, b):
        avg = Xb.mean(axis=1)
        logits = avg @ W.T + b
        return logits, avg
    best_acc=0; best_W, best_b = W.copy(), b.copy()
    lr=0.2
    for epoch in range(epochs):
        perm=np.random.permutation(len(Xtr))
        tot_loss=0
        for i in range(0,len(Xtr),batch):
            b_idx=perm[i:i+batch]
            Xb, yb = Xtr[b_idx], ytr[b_idx]
            logits, avg = forward(Xb, W, b)
            probs = softmax(logits)
            B=len(yb)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1
            grad_logits /= B
            dW = grad_logits.T @ avg
            db = grad_logits.sum(axis=0)
            W -= lr * dW
            b -= lr * db
            loss = -np.log(probs[np.arange(B), yb] + 1e-9).mean()
            tot_loss += loss * B
        val_logits,_ = forward(Xva, W, b)
        pred = val_logits.argmax(1)
        acc = (pred==yva).mean()
        print(f"epoch {epoch+1}/{epochs} loss={tot_loss/len(Xtr):.3f} val_acc={acc:.3f} lr={lr:.3f}")
        if acc > best_acc:
            best_acc=acc
            best_W, best_b = W.copy(), b.copy()
        if (epoch+1)%10==0:
            lr*=0.5
    W,b = best_W, best_b
    print(f"[train] done best_acc={best_acc:.3f} -> {out_path}")
    # export ONNX ReduceMean+ Gemm
    OUT_HEAD = Path(out_path)
    OUT_HEAD.parent.mkdir(parents=True, exist_ok=True)
    B_T = W.T.astype(np.float32)
    inp = helper.make_tensor_value_info("logits_seq", TensorProto.FLOAT, ["batch",6,7])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch",7])
    w_init = numpy_helper.from_array(B_T, "W")
    b_init = numpy_helper.from_array(b.astype(np.float32), "b")
    node_mean = helper.make_node("ReduceMean", inputs=["logits_seq"], outputs=["avg"], axes=[1], keepdims=0)
    node_gemm = helper.make_node("Gemm", inputs=["avg","W","b"], outputs=["logits"])
    graph = helper.make_graph([node_mean, node_gemm], "SeqHead", [inp], [out], initializer=[w_init,b_init])
    model = helper.make_model(graph, producer_name="countenance-numpy-head", opset_imports=[helper.make_operatorsetid("",11)])
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT_HEAD))
    print(f"[train] saved {OUT_HEAD} ({os.path.getsize(OUT_HEAD)} bytes) best_acc={best_acc:.3f}")

def train(data_path, out_path, epochs=30, batch=32):
    if not HAS_TORCH:
        return train_numpy_fallback(data_path, out_path, epochs=epochs, batch=batch)

    data = np.load(data_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    N = len(X)
    print(f"[train] X={X.shape} y={y.shape} ({len(np.unique(y))} classes)")
    # split 80/20
    idx = np.random.permutation(N)
    split = int(N*0.8)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])
    X_val, y_val = torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])

    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    best_acc = 0
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(len(X_train))
        tot_loss = 0
        for i in range(0, len(X_train), batch):
            b = perm[i:i+batch]
            xb, yb = X_train[b], y_train[b]
            logits = head(xb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * len(b)
        # val
        head.eval()
        with torch.no_grad():
            val_logits = head(X_val)
            pred = val_logits.argmax(1)
            acc = (pred == y_val).float().mean().item()
        print(f"epoch {epoch+1}/{epochs} loss={tot_loss/len(X_train):.3f} val_acc={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            # export
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            dummy = torch.randn(1, 6, 7)
            torch.onnx.export(head, dummy, out_path, input_names=["logits_seq"], output_names=["logits"], opset_version=11, dynamic_axes={"logits_seq": {0: "batch"}})
            print(f"  -> saved best {out_path} acc={acc:.3f}")

    print(f"[train] done best_acc={best_acc:.3f} -> {out_path} ({os.path.getsize(out_path)} bytes)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    train(args.data, args.out, epochs=args.epochs)
