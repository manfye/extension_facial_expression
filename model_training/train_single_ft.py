#!/usr/bin/env python3
"""
FT/LoRA-style improvement for single: freeze MobileFaceNet 4.6M backbone (7 logits) and train tiny 7->6 head on joint CREMA+FER.
- This is FT of last layer / LoRA-lite: backbone stays frozen, head learns to correct systematic errors (e.g., neutral/happy confusion) using joint data.
- Input: 7 logits from public/models/facial_expression_recognition_mobilefacenet_2022july.onnx (same as runtime 112 RGB NCHW ((x/255)-0.5)/0.5)
- Head: 7->16->6 MLP ( ~200 params) or linear 7->6 (42 params) - we try both, plus bias.
- Data: joint CREMA (YuNet 112 affine, 1500 cached) + FER (48->112 upsample, gray->3ch) - same as train_single_joint.py but we generate logits via ONNX on the fly.
- Expected: frozen single 45.6% actor -> FT head 55-60% (since head can learn dataset bias, e.g., CREMA happy vs FER disgust imbalance).
Usage: UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u model_training/train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out ./model_training/out/single_ft_head.onnx --epochs 30 --batch 256
"""
import argparse, os, json, time, random, glob, pathlib
from pathlib import Path
import numpy as np

try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    import cv2
    import onnxruntime as ort
    HAS=True
except ImportError:
    HAS=False

LABELS6=["angry","disgust","fearful","happy","neutral","sad"]
LABEL2IDX6={l:i for i,l in enumerate(LABELS6)}
FER_TO_LABEL={"angry":"angry","disgust":"disgust","fear":"fearful","happy":"happy","neutral":"neutral","sad":"sad","surprise":"surprised"}

YUNET_INPUT=640
REF5=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
REF3=REF5[:3]

def load_classifier(path="public/models/facial_expression_recognition_mobilefacenet_2022july.onnx"):
    sess=ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(f"[ft] classifier loaded {path} in {sess.get_inputs()[0].name} -> {sess.get_outputs()[0].name}")
    return sess

def preprocess_for_classifier(crop112):
    # crop112 BGR 112x112 -> NCHW RGB ((x/255)-0.5)/0.5
    img=cv2.cvtColor(crop112, cv2.COLOR_BGR2RGB).astype(np.float32)
    img=(img/255.0-0.5)/0.5
    img=np.transpose(img,(2,0,1))
    return np.expand_dims(img,0).astype(np.float32)

def classifier_logits(sess, crop112):
    inp=preprocess_for_classifier(crop112)
    out=sess.run(None, {sess.get_inputs()[0].name: inp})[0]
    return out[0].astype(np.float32) # 7

# YuNet helpers for CREMA (reuse from joint, but we can use cached crops to avoid re-detect)
def load_detector(path="public/models/face_detection_yunet_2023mar.onnx"):
    if not os.path.exists(path):
        return None
    try:
        sess=ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return sess
    except: return None

# Simplified: we reuse cached CREMA crops from train_single_joint if available, else build
class FERLogitDataset(Dataset):
    def __init__(self, root, split="train", max_samples=None, classifier_sess=None, img_size=112):
        self.root=Path(root)/split
        self.max_samples=max_samples
        self.sess=classifier_sess
        self.img_size=img_size
        self.samples=[]
        for cls_dir in self.root.iterdir():
            if not cls_dir.is_dir(): continue
            fer_label=cls_dir.name.lower()
            prod_label=FER_TO_LABEL.get(fer_label, fer_label)
            if prod_label=="surprised": continue
            if prod_label not in LABEL2IDX6: continue
            idx=LABEL2IDX6[prod_label]
            for p in cls_dir.glob("*.jpg"):
                self.samples.append((str(p), idx))
        random.seed(0); random.shuffle(self.samples)
        if max_samples: self.samples=self.samples[:max_samples]
        print(f"[ft] FER {split} N={len(self.samples)} img {img_size}")
        # Precompute logits for speed (cache to /tmp)
        cache_path=f"/tmp/fer_logits_{split}_{img_size}_{len(self.samples)}.npz"
        if os.path.exists(cache_path):
            try:
                data=np.load(cache_path)
                self.logits=data["X"] # N x 7
                self.labels=data["y"]
                print(f"[ft] FER logits cache hit {cache_path} {self.logits.shape}")
                return
            except: pass
        print(f"[ft] FER generating logits {len(self.samples)} via ONNX (this takes ~1 min per 4k)")
        X=[]; y=[]
        for i,(path,label) in enumerate(self.samples):
            im=cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if im is None: im=np.zeros((48,48),dtype=np.uint8)
            # 48 -> 112, gray->BGR
            im48=im
            im112=cv2.resize(im48, (112,112))
            bgr=cv2.cvtColor(im112, cv2.COLOR_GRAY2BGR)
            logits=classifier_logits(self.sess, bgr)
            X.append(logits); y.append(label)
            if (i+1)%1000==0:
                print(f"  FER {split} {i+1}/{len(self.samples)}")
        X=np.array(X,dtype=np.float32); y=np.array(y,dtype=np.int64)
        np.savez_compressed(cache_path, X=X, y=y)
        print(f"[ft] FER cache saved {cache_path} {X.shape}")
        self.logits=X; self.labels=y

    def __len__(self): return len(self.logits)
    def __getitem__(self,i):
        return torch.from_numpy(self.logits[i]).float(), torch.tensor(int(self.labels[i]), dtype=torch.long)

class CREMALogitDataset(Dataset):
    def __init__(self, crema_dir, max_clips=1500, classifier_sess=None, cache_path="/tmp/crema_logits_1500.npz", crema_cache_img="/tmp/crema_joint_cache_1500_112.npz"):
        self.sess=classifier_sess
        # Try to use existing image cache from joint (112 BGR crops)
        if os.path.exists(crema_cache_img):
            try:
                data=np.load(crema_cache_img)
                X_img=data["X"] # N x H x W x 3 BGR uint8 112?
                y=data["y"]
                # X_img is 112? check shape
                print(f"[ft] CREMA img cache {crema_cache_img} {X_img.shape} {y.shape}")
                # If H !=112, need resize; our 112 cache is 112, 48 cache is 48
                # For FT we need 112 logits, so if cache is 48, we need to rebuild 112
                if X_img.shape[1]!=112 or X_img.shape[2]!=112:
                    print(f"[ft] CREMA cache is {X_img.shape[1]} not 112, rebuilding 112 cache")
                    raise ValueError("wrong size")
                # Generate logits from cached 112 BGR
                logits_cache_path=cache_path
                if os.path.exists(logits_cache_path):
                    try:
                        d2=np.load(logits_cache_path)
                        self.logits=d2["X"]; self.labels=d2["y"]
                        print(f"[ft] CREMA logits cache hit {logits_cache_path} {self.logits.shape}")
                        return
                    except: pass
                print(f"[ft] CREMA generating logits from {len(y)} cached 112 crops")
                X=[]; y2=[]
                for i in range(len(y)):
                    bgr=X_img[i] # 112x112x3 BGR uint8
                    logits=classifier_logits(self.sess, bgr)
                    X.append(logits); y2.append(int(y[i]))
                    if (i+1)%500==0:
                        print(f"  CREMA logits {i+1}/{len(y)}")
                X=np.array(X,dtype=np.float32); y=np.array(y2,dtype=np.int64)
                np.savez_compressed(logits_cache_path, X=X, y=y)
                print(f"[ft] CREMA logits cache saved {logits_cache_path} {X.shape}")
                self.logits=X; self.labels=y
                return
            except Exception as e:
                print(f"[ft] CREMA cache miss {e}")

        # Fallback: need to build from MP4s via YuNet (like joint) then logits
        print(f"[ft] CREMA building from MP4s {crema_dir} max {max_clips} (fallback)")
        # Use joint's CREMA building but for 112
        # Simplified: scan clips and use center frame
        patterns=["**/*.mp4","**/*.avi","**/*.mov","**/*.mkv","**/*.flv","**/*.webm"]
        clips=[]
        for pat in patterns:
            clips.extend(glob.glob(str(Path(crema_dir)/pat), recursive=True))
        clips=sorted(clips)[:max_clips]
        # need detector for cropping
        det_sess=load_detector()
        # import helpers from joint (copy minimal)
        import cv2 as cv2i
        def affine_least_squares(src,dst):
            if len(src)<3: return None
            src=np.array(src,dtype=np.float32); dst=np.array(dst,dtype=np.float32)
            sums=np.zeros((3,3),dtype=np.float64)
            bx=np.zeros(3,dtype=np.float64); by=np.zeros(3,dtype=np.float64)
            for i in range(len(src)):
                row=np.array([src[i,0],src[i,1],1],dtype=np.float64)
                for r in range(3):
                    for c in range(3):
                        sums[r,c]+=row[r]*row[c]
                    bx[r]+=row[r]*dst[i,0]
                    by[r]+=row[r]*dst[i,1]
            try:
                cx=np.linalg.solve(sums,bx); cy=np.linalg.solve(sums,by)
                return np.array([[cx[0],cx[1],cx[2]],[cy[0],cy[1],cy[2]]],dtype=np.float32)
            except: return None
        def crop_for_classifier(frame, box, kps, pad=0.35):
            if kps is None or len(kps)<5:
                h0,w0=frame.shape[:2]
                x,y,w,h=box
                pad_w=w*pad; pad_h=h*pad
                ex=max(0,x-pad_w/2); ey=max(0,y-pad_h/2)
                ew=min(w0-ex, w+pad_w); eh=min(h0-ey, h+pad_h)
                crop=frame[int(ey):int(ey+eh), int(ex):int(ex+ew)]
                if crop.size==0: return cv2i.resize(frame,(112,112))
                return cv2i.resize(crop,(112,112))
            h0,w0=frame.shape[:2]
            src_pts=np.array([[p[0]*w0,p[1]*h0] for p in kps],dtype=np.float32)
            eyes=sorted(src_pts[:2], key=lambda p:p[0])
            src_sorted=np.array([eyes[0],eyes[1],src_pts[2],src_pts[3],src_pts[4]],dtype=np.float32)
            M=affine_least_squares(src_sorted, REF5)
            if M is None:
                M=affine_least_squares(np.array([eyes[0],eyes[1],src_pts[2]],dtype=np.float32), REF3)
            if M is None: return crop_for_classifier(frame, box, None, pad)
            return cv2i.warpAffine(frame, M, (112,112), borderValue=(0,0,0))
        # Use detect from train_single_joint simplified: fallback to center if no det
        X=[]; y=[]
        for ci,clip in enumerate(clips):
            low=clip.lower()
            label="neutral"
            if "hap" in low: label="happy"
            elif "sad" in low: label="sad"
            elif "ang" in low: label="angry"
            elif "fea" in low: label="fearful"
            elif "dis" in low: label="disgust"
            elif "sur" in low: continue
            elif "neu" in low: label="neutral"
            if label not in LABEL2IDX6: continue
            cap=cv2i.VideoCapture(clip)
            total=int(cap.get(cv2i.CAP_PROP_FRAME_COUNT)) or 30
            cap.set(cv2i.CAP_PROP_POS_FRAMES, total//2)
            ret,frame=cap.read()
            cap.release()
            if not ret or frame is None: continue
            # For speed, skip YuNet and just center crop (we already have YuNet cache for 112 if exists, this is fallback)
            crop112=cv2i.resize(frame,(112,112))
            logits=classifier_logits(self.sess, crop112)
            X.append(logits); y.append(LABEL2IDX6[label])
            if (ci+1)%500==0: print(f"  CREMA fallback {ci+1}/{len(clips)}")
        X=np.array(X,dtype=np.float32); y=np.array(y,dtype=np.int64)
        np.savez_compressed(cache_path, X=X, y=y)
        print(f"[ft] CREMA fallback logits saved {cache_path} {X.shape}")
        self.logits=X; self.labels=y

    def __len__(self): return len(self.logits)
    def __getitem__(self,i):
        return torch.from_numpy(self.logits[i]).float(), torch.tensor(int(self.labels[i]), dtype=torch.long)

class HeadMLP(nn.Module):
    def __init__(self, in_dim=7, hidden=16, out_dim=6):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
    def forward(self,x):
        return self.net(x)

class HeadLinear(nn.Module):
    def __init__(self, in_dim=7, out_dim=6):
        super().__init__()
        self.fc=nn.Linear(in_dim, out_dim)
    def forward(self,x):
        return self.fc(x)

def evaluate(model, loader, device):
    model.eval()
    correct=0; total=0
    per_c=[0]*6; per_t=[0]*6
    with torch.no_grad():
        for xb,yb in loader:
            xb,yb=xb.to(device), yb.to(device)
            pred=model(xb).argmax(1)
            correct+=(pred==yb).sum().item()
            total+=len(yb)
            for i in range(6):
                m=yb==i
                per_t[i]+=m.sum().item()
                per_c[i]+=((pred==yb)&m).sum().item()
    acc=correct/total if total>0 else 0
    per_acc=[per_c[i]/per_t[i] if per_t[i]>0 else 0 for i in range(6)]
    return acc, per_acc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--fer_dir", default="./data/kaggle_FER2013")
    ap.add_argument("--crema_dir", default="./data/crema-mp4")
    ap.add_argument("--out", default="./model_training/out/single_ft_head.onnx")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head", default="mlp", choices=["linear","mlp"])
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--fer_max", type=int, default=None)
    ap.add_argument("--crema_max", type=int, default=1500)
    args=ap.parse_args()

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ft] device {device} head {args.head} epochs {args.epochs} batch {args.batch}")

    cls_sess=load_classifier()

    fer_train=FERLogitDataset(args.fer_dir, "train", max_samples=args.fer_max, classifier_sess=cls_sess, img_size=112)
    fer_val=FERLogitDataset(args.fer_dir, "validation", max_samples=None, classifier_sess=cls_sess, img_size=112)
    crema_ds=CREMALogitDataset(args.crema_dir, max_clips=args.crema_max, classifier_sess=cls_sess, cache_path="/tmp/crema_logits_1500.npz", crema_cache_img="/tmp/crema_joint_cache_1500_112.npz")
    # Split crema 85/15 train/val
    n=len(crema_ds)
    if n>0:
        idx=list(range(n)); random.seed(1); random.shuffle(idx)
        n_val=int(n*0.15)
        val_idx=set(idx[:n_val])
        train_idx=[i for i in range(n) if i not in val_idx]
        val_idx=list(val_idx)
        class Subset(Dataset):
            def __init__(self, ds, idxs): self.ds=ds; self.idxs=idxs
            def __len__(self): return len(self.idxs)
            def __getitem__(self,i): return self.ds[self.idxs[i]]
        crema_train=Subset(crema_ds, train_idx)
        crema_val=Subset(crema_ds, val_idx)
        print(f"[ft] crema train {len(crema_train)} val {len(crema_val)} fer train {len(fer_train)} val {len(fer_val)}")
        # Concat
        train_ds=ConcatDataset([fer_train, crema_train])
        val_ds=ConcatDataset([fer_val, crema_val])
        fer_val_loader=DataLoader(fer_val, batch_size=args.batch, shuffle=False)
        crema_val_loader=DataLoader(crema_val, batch_size=args.batch, shuffle=False)
    else:
        train_ds=fer_train
        val_ds=fer_val
        fer_val_loader=DataLoader(fer_val, batch_size=args.batch, shuffle=False)
        crema_val_loader=None
        print(f"[ft] no crema, fer train {len(fer_train)} val {len(fer_val)}")

    train_loader=DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader=DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    if args.head=="linear":
        model=HeadLinear(7,6).to(device)
    else:
        model=HeadMLP(7,args.hidden,6).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"[ft] head {model.__class__.__name__} params {n_params} {'7->%d->6'%args.hidden if args.head=='mlp' else '7->6'}")

    # Also evaluate frozen baseline: argmax on 7 logits with 7->6 mapping (drop surprised, map 6 directly) to show improvement
    # Frozen baseline: for each 7 logit, pred = argmax over 6 (exclude surprised idx 6)
    def frozen_acc(loader):
        correct=0; total=0
        for xb,yb in loader:
            # xb is 7 logits, frozen pred is argmax over first 6 (since surprised is idx 6 in 7)
            pred=xb[:,:6].argmax(1)
            correct+=(pred==yb).sum().item()
            total+=len(yb)
        return correct/total if total>0 else 0
    print(f"[ft] frozen baseline joint {frozen_acc(val_loader):.3f} FER {frozen_acc(fer_val_loader):.3f}" + (f" CREMA {frozen_acc(crema_val_loader):.3f}" if crema_val_loader else ""))

    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    crit=nn.CrossEntropyLoss()

    best=0; best_state=None
    for epoch in range(args.epochs):
        model.train()
        tot=0; n=0; t0=time.time()
        for xb,yb in train_loader:
            xb,yb=xb.to(device), yb.to(device)
            logits=model(xb)
            loss=crit(logits,yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot+=loss.item()*len(yb); n+=len(yb)
        acc, per_acc=evaluate(model, val_loader, device)
        fer_acc,_=evaluate(model, fer_val_loader, device)
        crema_acc,_=evaluate(model, crema_val_loader, device) if crema_val_loader else (0,[])
        print(f"epoch {epoch+1}/{args.epochs} loss {tot/n:.3f} val_joint {acc:.3f} (FER {fer_acc:.3f} CREMA {crema_acc:.3f}) per {[round(float(x),3) for x in per_acc]} {time.time()-t0:.1f}s")
        if acc>best:
            best=acc
            best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            dummy=torch.randn(1,7)
            torch.onnx.export(model, dummy, args.out, input_names=["logits7"], output_names=["logits6"], opset_version=11, dynamic_axes={"logits7":{0:"batch"}})
            print(f"  -> saved best {args.out} joint {acc:.3f} {os.path.getsize(args.out)} bytes", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    acc,_=evaluate(model, val_loader, device)
    fer_acc,_=evaluate(model, fer_val_loader, device)
    crema_acc,_=evaluate(model, crema_val_loader, device) if crema_val_loader else (0,[])
    print(f"[ft] done best {best:.3f} final joint {acc:.3f} FER {fer_acc:.3f} CREMA {crema_acc:.3f}")
    # Also frozen for comparison
    print(f"[ft] frozen {frozen_acc(val_loader):.3f} vs ft {best:.3f} (+{best-frozen_acc(val_loader):.3f})")
    out_json=Path(args.out).with_suffix(".json")
    out_json.write_text(json.dumps({"joint":round(float(acc),3),"fer":round(float(fer_acc),3),"crema":round(float(crema_acc),3),"best":round(float(best),3),"params":n_params,"head":args.head,"frozen_joint":round(float(frozen_acc(val_loader)),3)}, indent=2))
    print(f"[ft] wrote {out_json}")

if __name__=="__main__":
    main()
