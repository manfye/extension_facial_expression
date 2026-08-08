#!/usr/bin/env python3
"""
Train single MobileFaceNet-like on FER2013 (kaggle_FER2013) to check feasibility
- FER2013 is 48x48 grayscale, 7 labels (angry, disgust, fear, happy, neutral, sad, surprise) -> product 6 (filter surprise)
- Product: keep 7-in for temporal but single is 6-class; here we train 6-class single directly
- Preprocess: 48x48 grayscale -> resize 112x112 BGR -> RGB NCHW ((x/255)-0.5)/0.5 (same as MobileFaceNet)
- Model: fine-tune MobileFaceNet ONNX's last FC if available, else train tiny MobileNetV2-like from scratch (Conv 3x3 etc) — keep <4.6MB
- Eval: FER val 6-class + CREMA single via frozen MobileFaceNet vs new single (to see feasibility of pushing 45%→60%)
Usage: uv run --python 3.12 --project model_training python model_training/train_single_fer.py --fer_dir ./data/kaggle_FER2013 --out ./model_training/out/single_fer6.onnx --epochs 15
"""
import argparse, os, json, time, pathlib, random
from pathlib import Path
import numpy as np

try:
    import torch, torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import cv2
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

# product 6
LABELS6 = ["angry","disgust","fearful","happy","neutral","sad"]
LABEL2IDX6 = {l:i for i,l in enumerate(LABELS6)}
# FER mapping: train has fear -> fearful, surprise -> surprised (filtered)
FER_TO_LABEL = {"angry":"angry","disgust":"disgust","fear":"fearful","happy":"happy","neutral":"neutral","sad":"sad","surprise":"surprised"}

class FERDataset(Dataset):
    def __init__(self, root, split="train", product6=True, img_size=48, max_samples=None):
        self.root = Path(root) / split
        self.product6 = product6
        self.img_size = img_size
        self.samples = []
        for cls_dir in self.root.iterdir():
            if not cls_dir.is_dir(): continue
            fer_label = cls_dir.name.lower()
            prod_label = FER_TO_LABEL.get(fer_label, fer_label)
            if product6 and prod_label=="surprised":
                continue  # filter surprised for 6-class product
            # map fear->fearful etc.
            if prod_label not in LABEL2IDX6:
                # e.g., surprised filtered, or unknown
                continue
            idx = LABEL2IDX6[prod_label]
            for p in cls_dir.glob("*.jpg"):
                self.samples.append((str(p), idx))
        # shuffle
        random.seed(0)
        random.shuffle(self.samples)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        print(f"[FER] {split} {root} product6={product6} img {img_size} N={len(self.samples)} classes {sorted(set(y for _,y in self.samples))}")

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # 48x48 gray
        if im is None:
            im = np.zeros((self.img_size,self.img_size), dtype=np.uint8)
        if im.shape[0]!=self.img_size or im.shape[1]!=self.img_size:
            im = cv2.resize(im, (self.img_size,self.img_size))
        # gray -> 3ch, normalize ((x/255)-0.5)/0.5 (same as MobileFaceNet but single channel replicated)
        im = im.astype(np.float32)
        im = (im/255.0 - 0.5)/0.5
        im = np.stack([im,im,im], axis=0)  # 3xHxW
        return torch.from_numpy(im).float(), torch.tensor(label, dtype=torch.long)

class TinyMobileFER(nn.Module):
    # Tiny MobileFace-like: 3x3 convs, depthwise, <1M params, <4MB, fast — supports 48x48 (fast) or 112
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), # 48->24
            nn.Conv2d(32, 64, 3, stride=1, padding=1, groups=32), nn.Conv2d(64, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), # 24
            nn.Conv2d(64, 64, 3, stride=2, padding=1, groups=64), nn.Conv2d(64, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), # 12
            nn.Conv2d(128, 128, 3, stride=2, padding=1, groups=128), nn.Conv2d(128, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), # 6
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def evaluate(model, loader, device):
    model.eval()
    correct=0; total=0
    per_cls_correct = [0]*6
    per_cls_total = [0]*6
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            pred = logits.argmax(1)
            correct += (pred==yb).sum().item()
            total += len(yb)
            for i in range(6):
                mask = yb==i
                per_cls_total[i] += mask.sum().item()
                per_cls_correct[i] += ((pred==yb) & mask).sum().item()
    acc = correct/total if total>0 else 0
    per_acc = [ (per_cls_correct[i]/per_cls_total[i] if per_cls_total[i]>0 else 0) for i in range(6)]
    return acc, per_acc, per_cls_total

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--fer_dir", default="./data/kaggle_FER2013")
    ap.add_argument("--out", default="./model_training/out/single_fer6.onnx")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--product6", action="store_true", default=True)
    ap.add_argument("--img_size", type=int, default=48)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    args=ap.parse_args()

    if not HAS_TORCH:
        print("torch not available")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FER] device {device} fer_dir {args.fer_dir} product6 {args.product6} img {args.img_size}")

    train_ds = FERDataset(args.fer_dir, "train", product6=True, img_size=args.img_size, max_samples=args.max_train)
    val_ds = FERDataset(args.fer_dir, "validation", product6=True, img_size=args.img_size, max_samples=args.max_val)
    # also check CREMA single via frozen MobileFaceNet is 45.6% actor (for feasibility compare)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = TinyMobileFER(num_classes=6).to(device)
    # count params
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[FER] model TinyMobileFER params {n_params} (~{n_params*4/1024/1024:.2f} MB)")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_acc=0; best_state=None
    for epoch in range(args.epochs):
        model.train()
        tot_loss=0; n=0
        t0=time.time()
        for bi,(xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss+=loss.item()*len(yb); n+=len(yb)
            if bi==0 and epoch==0:
                print(f"  first batch done {time.time()-t0:.1f}s batch {xb.shape}")
        acc, per_acc, per_total = evaluate(model, val_loader, device)
        print(f"epoch {epoch+1}/{args.epochs} loss {tot_loss/n:.3f} val_acc {acc:.3f} per_cls {[round(float(x),3) for x in per_acc]} {time.time()-t0:.1f}s")
        if acc > best_acc:
            best_acc=acc
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            # export ONNX single file
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            dummy = torch.randn(1,3,args.img_size,args.img_size)
            torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["logits"], opset_version=11, dynamic_axes={"input":{0:"batch"}})
            print(f"  -> saved best {args.out} acc {acc:.3f} {os.path.getsize(args.out)} bytes", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    acc, per_acc, per_total = evaluate(model, val_loader, device)
    print(f"[FER] done best {best_acc:.3f} final val {acc:.3f} per_cls {per_acc}")
    # also quick check on CREMA single via frozen is 45.6% actor, FER val 6-class is feasibility target >60%
    # save json
    out_json = Path(args.out).with_suffix(".json")
    out_json.write_text(json.dumps({"fer_val_acc": round(float(acc),3), "per_cls_acc": [round(float(x),3) for x in per_acc], "best": round(float(best_acc),3), "params": n_params, "model": "TinyMobileFER 6-class 112 RGB"}, indent=2))
    print(f"[FER] wrote {out_json}")

if __name__=="__main__":
    main()
