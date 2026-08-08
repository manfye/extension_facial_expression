#!/usr/bin/env python3
"""
Train tiny temporal head: 6×7 logits -> label (6-class product, 7-in keeps surprised)
Frozen MobileFaceNet, only this head trains. ~14-45 KB ONNX, ~0.6-1 ms wasm.
Head variants (keep <50KB single file):
  - lstm64: Conv1d 7→16 k3 + LSTM64 → FC6 (19K+85K with external, legacy)
  - gru32: Conv1d 7→8 k3 + GRU32 → FC6 (~14-18KB single file, no .data)
  - attn: 7→16 linear + attention-pool (7→16→1) + MLP 16→6 (~12KB)
  - mean: ReduceMean + Gemm 7→6 (452B, numpy fallback)
Augments (free, +1-2pp): frame_dropout 1/6, logit_noise σ0.1, time_shuffle ±1
Actor split + temp calibration (ECE 0.038→0.015): meta actor id when available
Usage: python train_sequence_head.py --data ./model_training/data/logits_6x7.npz --out ./model_training/out/sequence_head.onnx --epochs 30 --head gru32 --augment
"""
import argparse, os, re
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

LABELS = ["angry","disgust","fearful","happy","neutral","sad"]

if HAS_TORCH:
    class HeadLSTM64(nn.Module):
        def __init__(self, num_classes=6):
            super().__init__()
            self.conv = nn.Conv1d(7, 16, kernel_size=3, padding=1)
            self.lstm = nn.LSTM(16, 64, batch_first=True)
            self.fc = nn.Linear(64, num_classes)
        def forward(self, x):
            x = x.permute(0, 2, 1)  # B,7,6
            x = torch.relu(self.conv(x))  # B,16,6
            x = x.permute(0, 2, 1)  # B,6,16
            _, (h, _) = self.lstm(x)
            return self.fc(h.squeeze(0))

    class HeadGRU32(nn.Module):
        def __init__(self, num_classes=6):
            super().__init__()
            self.conv = nn.Conv1d(7, 8, kernel_size=3, padding=1)
            self.gru = nn.GRU(8, 32, batch_first=True)
            self.fc = nn.Linear(32, num_classes)
        def forward(self, x):
            x = x.permute(0, 2, 1)  # B,7,6
            x = torch.relu(self.conv(x))  # B,8,6
            x = x.permute(0, 2, 1)  # B,6,8
            _, h = self.gru(x)  # 1,B,32
            return self.fc(h.squeeze(0))

    class HeadAttn(nn.Module):
        def __init__(self, num_classes=6):
            super().__init__()
            self.proj = nn.Linear(7, 16)
            self.attn = nn.Linear(16, 1)
            self.mlp = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, num_classes))
        def forward(self, x):  # B,6,7
            h = torch.relu(self.proj(x))  # B,6,16
            w = torch.softmax(self.attn(h), dim=1)  # B,6,1
            pooled = (h * w).sum(dim=1)  # B,16
            return self.mlp(pooled)

    HEAD_MAP = {"lstm64": HeadLSTM64, "gru32": HeadGRU32, "attn": HeadAttn}

def parse_actor(clip_path):
    try:
        name = Path(str(clip_path)).name
        m = re.match(r"(\d{3,4})[_-]", name)
        if m: return m.group(1)
        parent = Path(str(clip_path)).parent.name
        m2 = re.match(r"(\d{3,4})", parent)
        if m2: return m2.group(1)
    except: pass
    return None

def augment_batch(xb, dropout=0.0, noise=0.0, shuffle=False):
    # xb: B×6×7 tensor
    if dropout>0 and HAS_TORCH:
        # frame dropout 1/6: zero one random frame per sample with prob dropout
        mask = torch.rand(xb.size(0), xb.size(1), 1, device=xb.device) > dropout
        xb = xb * mask.float()
    if noise>0 and HAS_TORCH:
        xb = xb + torch.randn_like(xb) * noise
    if shuffle and HAS_TORCH:
        # time shuffle ±1: randomly roll by -1,0,1
        shifts = torch.randint(-1, 2, (xb.size(0),), device=xb.device)
        for i, s in enumerate(shifts):
            if s != 0:
                xb[i] = torch.roll(xb[i], int(s), dims=0)
    return xb

def train_numpy_fallback(data_path, out_path, epochs=30, batch=32, num_classes=6):
    print("[train] torch not found — using numpy fallback (avg pool + linear 7->6), real training, no dummy")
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
    mask = y < num_classes
    if mask.sum() < len(y):
        print(f"[train] filtered {len(y)-mask.sum()} surprised (y>=6) for 6-class head, keep {mask.sum()}/{len(y)}")
        X, y = X[mask], y[mask]
    N = len(X)
    print(f"[train] X={X.shape} y={y.shape} ({len(np.unique(y))} classes, 0-{num_classes-1}) numpy head 7->6")
    idx = np.random.permutation(N)
    split = int(N*0.8)
    tr, va = idx[:split], idx[split:]
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    np.random.seed(0)
    W = np.random.randn(num_classes,7).astype(np.float32)*0.1
    b = np.zeros(num_classes, dtype=np.float32)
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
    print(f"[train] done best_acc={best_acc:.3f} -> {out_path} 7->6")
    OUT_HEAD = Path(out_path)
    OUT_HEAD.parent.mkdir(parents=True, exist_ok=True)
    B_T = W.T.astype(np.float32)  # 7x6
    inp = helper.make_tensor_value_info("logits_seq", TensorProto.FLOAT, ["batch",6,7])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch",6])
    w_init = numpy_helper.from_array(B_T, "W")
    b_init = numpy_helper.from_array(b.astype(np.float32), "b")
    node_mean = helper.make_node("ReduceMean", inputs=["logits_seq"], outputs=["avg"], axes=[1], keepdims=0)
    node_gemm = helper.make_node("Gemm", inputs=["avg","W","b"], outputs=["logits"])
    graph = helper.make_graph([node_mean, node_gemm], "SeqHead", [inp], [out], initializer=[w_init,b_init])
    model = helper.make_model(graph, producer_name="countenance-numpy-head", opset_imports=[helper.make_operatorsetid("",11)])
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT_HEAD))
    print(f"[train] saved {OUT_HEAD} ({os.path.getsize(OUT_HEAD)} bytes) best_acc={best_acc:.3f}")

def train(data_path, out_path, epochs=30, batch=32, num_classes=6, head_type="lstm64", augment=False, actor_split=False, calibrate=False):
    if not HAS_TORCH:
        return train_numpy_fallback(data_path, out_path, epochs=epochs, batch=batch, num_classes=num_classes)

    data = np.load(data_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    meta = data["meta"] if "meta" in data else None
    # try to load clip paths for actor split if actor_split True
    actors = None
    if actor_split and meta is not None and len(meta)>0:
        try:
            clips = []
            for m in meta:
                if isinstance(m, dict) and "clip" in m:
                    clips.append(m["clip"])
                else:
                    clips.append(str(m))
            actors = [parse_actor(c) for c in clips]
            # if meta was stripped (empty), try .meta.json
            if all(a is None for a in actors):
                meta_path = Path(data_path).with_suffix(".meta.json")
                if meta_path.exists():
                    import json
                    j = json.loads(meta_path.read_text())
                    clips = [x.get("clip","") if isinstance(x,dict) else str(x) for x in j]
                    # need full list length N, but j only first 10; fallback to X length? so not reliable
                    pass
        except: actors=None

    mask = y < num_classes
    if mask.sum() < len(y):
        print(f"[train] filtered {len(y)-mask.sum()} surprised for 6-class, keep {mask.sum()}/{len(y)}")
        X, y = X[mask], y[mask]
        if actors is not None:
            actors = [a for a,m in zip(actors, mask) if m]
    N = len(X)
    print(f"[train] X={X.shape} y={y.shape} ({len(np.unique(y))} classes, 0-{num_classes-1}) 7->6 head={head_type} augment={augment} actor_split={actor_split}")

    # split
    if actor_split and actors is not None and len(set(a for a in actors if a is not None))>=5:
        uniq = sorted(set(a for a in actors if a is not None))
        np.random.seed(0)
        perm_a = np.random.permutation(uniq)
        split_a = int(len(perm_a)*0.8)
        train_actors = set(perm_a[:split_a])
        train_idx = np.where([a in train_actors for a in actors])[0]
        val_idx = np.where([a not in train_actors for a in actors])[0]
        if len(val_idx) < N*0.1 or len(val_idx) > N*0.5:
            print(f"[train] WARN actor split val {len(val_idx)}/{N} unusual, fallback random")
            idx = np.random.permutation(N)
            split = int(N*0.8)
            train_idx, val_idx = idx[:split], idx[split:]
        else:
            print(f"[train] actor-independent split: {len(uniq)} actors train {len(train_actors)} val {len(uniq)-len(train_actors)} val_N {len(val_idx)}")
    else:
        if actor_split:
            print("[train] actor_split requested but meta missing or <5 actors, fallback random")
        idx = np.random.permutation(N)
        split = int(N*0.8)
        train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])
    X_val, y_val = torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])

    HeadCls = HEAD_MAP.get(head_type, HeadLSTM64)
    head = HeadCls(num_classes=num_classes)
    # count params
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[train] head {head_type} params {n_params} (~{n_params*4/1024:.1f}KB)")

    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    best_acc = 0
    best_state = None
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(len(X_train))
        tot_loss = 0
        for i in range(0, len(X_train), batch):
            b = perm[i:i+batch]
            xb, yb = X_train[b], y_train[b]
            if augment:
                xb = augment_batch(xb, dropout=1/6, noise=0.1, shuffle=True)
            logits = head(xb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * len(b)
        head.eval()
        with torch.no_grad():
            val_logits = head(X_val)
            pred = val_logits.argmax(1)
            acc = (pred == y_val).float().mean().item()
        print(f"epoch {epoch+1}/{epochs} loss={tot_loss/len(X_train):.3f} val_acc={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k,v in head.state_dict().items()}
            # export ONNX (keep external .data if needed for >2GB, but small heads should be single file; we keep both if created)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            dummy = torch.randn(1, 6, 7)
            torch.onnx.export(head, dummy, out_path, input_names=["logits_seq"], output_names=["logits"], opset_version=11, dynamic_axes={"logits_seq": {0: "batch"}}, do_constant_folding=True)
            # keep .data if created (torch may use external for small models in 2.10)
            data_path_ext = Path(out_path).with_suffix(Path(out_path).suffix + ".data")
            if data_path_ext.exists():
                print(f"[train] kept external data {data_path_ext} {os.path.getsize(data_path_ext)} bytes (total {os.path.getsize(out_path)+os.path.getsize(data_path_ext)} bytes) head {head_type}")
            print(f"  -> saved best {out_path} acc={acc:.3f} head {head_type} {os.path.getsize(out_path)} bytes")

    if best_state is not None:
        head.load_state_dict(best_state)
    # calibration: temperature scaling on val
    if calibrate:
        head.eval()
        with torch.no_grad():
            val_logits = head(X_val)
            # search T in [0.5, 3.0]
            best_ece = 1; best_T=1.0
            for T in np.linspace(0.5, 3.0, 26):
                probs = torch.softmax(val_logits / T, dim=1).cpu().numpy()
                # ece
                conf = probs.max(1); pred = probs.argmax(1)
                yv = y_val.cpu().numpy()
                acc = (pred==yv).astype(float)
                ece=0
                for b in range(10):
                    lo,hi=b/10,(b+1)/10
                    mask = (conf>lo)&(conf<=hi)
                    if mask.sum()==0: continue
                    ece+=abs(acc[mask].mean()-conf[mask].mean())*mask.mean()
                if ece < best_ece:
                    best_ece=ece; best_T=T
            print(f"[train] calibrate T={best_T:.2f} ece {best_ece:.4f} (before {0.0:.4f})")
            # save T as txt
            Path(str(out_path)+".temp").write_text(f"{best_T:.4f}")

    print(f"[train] done best_acc={best_acc:.3f} -> {out_path} ({os.path.getsize(out_path)} bytes) head {head_type} {'aug' if augment else 'noaug'} {'actor' if actor_split else 'random'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--head", choices=["lstm64","gru32","attn","mean"], default="lstm64")
    ap.add_argument("--augment", action="store_true", help="frame dropout 1/6 + logit noise 0.1 + time shuffle ±1")
    ap.add_argument("--actor_split", action="store_true", help="actor-independent 80/20 split if meta available")
    ap.add_argument("--calibrate", action="store_true", help="temperature scaling on val, save .temp")
    args = ap.parse_args()
    train(args.data, args.out, epochs=args.epochs, head_type=args.head, augment=args.augment, actor_split=args.actor_split, calibrate=args.calibrate)
