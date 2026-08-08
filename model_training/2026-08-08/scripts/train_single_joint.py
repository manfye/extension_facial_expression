#!/usr/bin/env python3
"""
Joint CREMA + FER2013 trainer for single 6-class (angry,disgust,fearful,happy,neutral,sad).
- CREMA: color MP4s, YuNet 640 letterbox -> 112 affine (same as runtime prepare_data.py) -> resize to img_size (48 for speed, 112 for deploy)
- FER: 48x48 grayscale -> 3ch replicate -> same normalize ((x/255)-0.5)/0.5
- Product 6-class: surprise filtered, fear->fearful. CREMA labels parsed from filename, FER from folder.
- Model: TinyMobileFER 34K (fast) or we can bump to 200K for better single; keep 48 for training, export 48 or 112 as needed.
- Use uv: UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u model_training/train_single_joint.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out ./model_training/out/single_joint6.onnx --epochs 10 --batch 128 --img_size 48 --max_train 8000 --crema_max 2000
"""
import argparse, os, json, time, random, glob, pathlib
from pathlib import Path
import numpy as np

try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    import cv2
    import onnxruntime as ort
    HAS = True
except ImportError:
    HAS=False

LABELS6=["angry","disgust","fearful","happy","neutral","sad"]
LABEL2IDX6={l:i for i,l in enumerate(LABELS6)}
FER_TO_LABEL={"angry":"angry","disgust":"disgust","fear":"fearful","happy":"happy","neutral":"neutral","sad":"sad","surprise":"surprised"}

# YuNet helpers (copied from prepare_data.py, trimmed)
YUNET_INPUT=640
STRIDES=[8,16,32]
SCORE_TH=0.6
NMS_IOU=0.3
REF5=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
REF3=REF5[:3]

def load_detector(path="public/models/face_detection_yunet_2023mar.onnx"):
    if not HAS or not os.path.exists(path):
        print(f"[joint] detector {path} missing -> fallback center crop")
        return None
    try:
        sess=ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        print(f"[joint] detector loaded {path}")
        return sess
    except Exception as e:
        print(f"[joint] detector load fail {e}")
        return None

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1])
    x2=min(a[0]+a[2], b[0]+b[2]); y2=min(a[1]+a[3], b[1]+b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0

def nms(dets):
    dets=sorted(dets, key=lambda x: x[2], reverse=True)[:50]
    kept=[]
    for cand in dets:
        if any(iou(cand[0], k[0])>=NMS_IOU for k in kept):
            continue
        kept.append(cand)
    return kept

def detect_faces_yunet(sess, frame, min_face=18):
    if sess is None:
        h,w=frame.shape[:2]
        return [([0,0,w,h], None, 1.0)]
    h0,w0=frame.shape[:2]
    scale=min(YUNET_INPUT/w0, YUNET_INPUT/h0)
    sw,sh=int(round(w0*scale)), int(round(h0*scale))
    canvas=np.zeros((YUNET_INPUT,YUNET_INPUT,3), dtype=np.uint8)
    resized=cv2.resize(frame,(sw,sh))
    canvas[0:sh,0:sw]=resized
    blob=np.zeros((1,3,YUNET_INPUT,YUNET_INPUT), dtype=np.float32)
    b,g,r=cv2.split(canvas)
    blob[0,0]=b; blob[0,1]=g; blob[0,2]=r
    inp_name=sess.get_inputs()[0].name
    try:
        outs=sess.run(None, {inp_name: blob})
        if len(outs)==12:
            out_dict={}
            for i,s in enumerate(STRIDES):
                out_dict[f"cls_{s}"]=outs[i*4]
                out_dict[f"obj_{s}"]=outs[i*4+1]
                out_dict[f"bbox_{s}"]=outs[i*4+2]
                out_dict[f"kps_{s}"]=outs[i*4+3]
        else:
            raise ValueError("unexpected outs")
        dets=[]
        for stride in STRIDES:
            cols=YUNET_INPUT//stride; rows=YUNET_INPUT//stride
            cls=out_dict[f"cls_{stride}"].flatten()
            obj=out_dict[f"obj_{stride}"].flatten()
            bbox=out_dict[f"bbox_{stride}"].reshape(-1,4)
            kps=out_dict[f"kps_{stride}"].reshape(-1,10)
            for r in range(rows):
                for c in range(cols):
                    idx=r*cols+c
                    cls_s=float(np.clip(cls[idx] if idx<len(cls) else 0,0,1))
                    obj_s=float(np.clip(obj[idx] if idx<len(obj) else 0,0,1))
                    score=np.sqrt(cls_s*obj_s)
                    if score < SCORE_TH: continue
                    bx,by,bw,bh=bbox[idx]
                    cx=(c+bx)*stride; cy=(r+by)*stride
                    w=np.exp(bw)*stride; h=np.exp(bh)*stride
                    x1=cx-w/2; y1=cy-h/2
                    kp_raw=[]
                    for n in range(5):
                        kx=kps[idx,2*n]+c; ky=kps[idx,2*n+1]+r
                        kp_raw.append([kx*stride/scale/w0, ky*stride/scale/h0])
                    if len(kp_raw)==5:
                        mouth=sorted(kp_raw[3:5], key=lambda p:p[0])
                        kp_raw=[kp_raw[0],kp_raw[1],kp_raw[2],mouth[0],mouth[1]]
                    box=[x1/scale, y1/scale, w/scale, h/scale]
                    dets.append((box,kp_raw,score))
        dets=nms(dets)
        dets=[d for d in dets if min(d[0][2],d[0][3])>=min_face]
        if not dets:
            h,w=frame.shape[:2]
            return [([0,0,w,h], None, 0.5)]
        return dets
    except Exception as e:
        try:
            detector=cv2.FaceDetectorYN_create("public/models/face_detection_yunet_2023mar.onnx","", (YUNET_INPUT,YUNET_INPUT), SCORE_TH, NMS_IOU, 5000)
            detector.setInputSize((w0,h0))
            _, faces=detector.detect(frame)
            if faces is not None and len(faces)>0:
                out=[]
                for f in faces:
                    x,y,w,h,score=f[0],f[1],f[2],f[3],f[14]
                    if min(w,h) < min_face: continue
                    kps=[[f[4],f[5]],[f[6],f[7]],[f[8],f[9]],[f[10],f[11]],[f[12],f[13]]]
                    kps_n=[[p[0]/w0,p[1]/h0] for p in kps]
                    kps_n[3],kps_n[4]=sorted(kps_n[3:5], key=lambda p:p[0])
                    out.append(([x,y,w,h], kps_n, float(score)))
                return nms(out) if out else [([0,0,w0,h0], None, 0.5)]
        except Exception:
            pass
        h,w=frame.shape[:2]
        return [([0,0,w,h], None, 0.5)]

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
    except np.linalg.LinAlgError:
        return None

def crop_for_classifier(frame, box, kps, pad_ratio=0.25):
    if kps is None or len(kps)<5:
        h0,w0=frame.shape[:2]
        x,y,w,h=box
        pad_w=w*pad_ratio; pad_h=h*pad_ratio
        ex=max(0,x-pad_w/2); ey=max(0,y-pad_h/2)
        ew=min(w0-ex, w+pad_w); eh=min(h0-ey, h+pad_h)
        ew=max(1,ew); eh=max(1,eh)
        crop=frame[int(ey):int(ey+eh), int(ex):int(ex+ew)]
        if crop.size==0:
            return cv2.resize(frame,(112,112))
        return cv2.resize(crop,(112,112))
    h0,w0=frame.shape[:2]
    src_pts=np.array([[p[0]*w0,p[1]*h0] for p in kps],dtype=np.float32)
    eyes=sorted(src_pts[:2], key=lambda p:p[0])
    src_sorted=np.array([eyes[0],eyes[1],src_pts[2],src_pts[3],src_pts[4]],dtype=np.float32)
    M=affine_least_squares(src_sorted, REF5)
    if M is None:
        src3=np.array([eyes[0],eyes[1],src_pts[2]],dtype=np.float32)
        M=affine_least_squares(src3, REF3)
    if M is None:
        return crop_for_classifier(frame, box, None, pad_ratio)
    return cv2.warpAffine(frame, M, (112,112), borderValue=(0,0,0))

class FERDataset(Dataset):
    def __init__(self, root, split="train", img_size=48, max_samples=None):
        self.root=Path(root)/split
        self.img_size=img_size
        self.samples=[]
        for cls_dir in self.root.iterdir():
            if not cls_dir.is_dir(): continue
            fer_label=cls_dir.name.lower()
            prod_label=FER_TO_LABEL.get(fer_label,fer_label)
            if prod_label=="surprised": continue
            if prod_label not in LABEL2IDX6: continue
            idx=LABEL2IDX6[prod_label]
            for p in cls_dir.glob("*.jpg"):
                self.samples.append((str(p), idx))
        random.seed(0); random.shuffle(self.samples)
        if max_samples is not None:
            self.samples=self.samples[:max_samples]
        print(f"[joint] FER {split} N={len(self.samples)} img {img_size}")
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        path,label=self.samples[i]
        im=cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if im is None: im=np.zeros((self.img_size,self.img_size),dtype=np.uint8)
        if im.shape[0]!=self.img_size or im.shape[1]!=self.img_size:
            im=cv2.resize(im,(self.img_size,self.img_size))
        im=im.astype(np.float32); im=(im/255.0-0.5)/0.5
        im=np.stack([im,im,im],axis=0)
        return torch.from_numpy(im).float(), torch.tensor(label,dtype=torch.long)

class CREMADataset(Dataset):
    def __init__(self, crema_dir, split="train", img_size=48, max_clips=None, cache_path=None, det_sess=None, use_detector=True, pad=0.35):
        self.img_size=img_size
        patterns=["**/*.mp4","**/*.avi","**/*.mov","**/*.mkv","**/*.flv","**/*.webm"]
        clips=[]
        for pat in patterns:
            clips.extend(glob.glob(str(Path(crema_dir)/pat), recursive=True))
        clips=sorted(clips)
        if max_clips: clips=clips[:max_clips]
        # split by actor for CREMA independent: parse actor id from filename like 1001_DFA_ANG_XX -> 1001
        # For single we still want actor split for val, but here we just load all and let caller split via ConcatDataset + random split
        self.clips=clips
        self.det_sess=det_sess
        self.use_detector=use_detector
        self.pad=pad
        # Pre-extract crops to cache to avoid per-epoch YuNet
        self.cache_path=cache_path
        self.samples=[] # list of (crop_path or array, label) — we cache to npz
        if cache_path and os.path.exists(cache_path):
            try:
                data=np.load(cache_path, allow_pickle=True)
                self.cached_X=data["X"] # N x H x W x 3? or N x 3 x H x W
                self.cached_y=data["y"]
                print(f"[joint] CREMA cache loaded {cache_path} N={len(self.cached_y)}")
                return
            except Exception as e:
                print(f"[joint] cache load fail {e}, rebuilding")
        # Build cache
        print(f"[joint] CREMA building cache {len(clips)} clips -> {cache_path} (YuNet {use_detector} pad {pad}) this may take 2-3 min for 2000 clips")
        X_list=[]; y_list=[]
        LABEL_MAP={"angry":0,"disgust":1,"fearful":2,"happy":3,"neutral":4,"sad":5}
        for ci,clip in enumerate(clips):
            low=clip.lower()
            label="neutral"
            if "hap" in low: label="happy"
            elif "sad" in low: label="sad"
            elif "ang" in low: label="angry"
            elif "fea" in low: label="fearful"
            elif "dis" in low: label="disgust"
            elif "sur" in low: continue # skip surprised
            elif "neu" in low: label="neutral"
            if label not in LABEL_MAP: continue
            # sample 1 frame per clip (center) for single, not 6
            cap=cv2.VideoCapture(clip)
            total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 30
            mid=total//2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ret,frame=cap.read()
            cap.release()
            if not ret or frame is None:
                continue
            # detect + crop
            dets=detect_faces_yunet(det_sess, frame, min_face=18)
            dets=sorted(dets, key=lambda x: (x[2], x[0][2]*x[0][3]), reverse=True)
            box,kps,score=dets[0]
            crop112=crop_for_classifier(frame, box, kps, pad_ratio=pad) if use_detector else cv2.resize(frame,(112,112))
            # resize to img_size
            crop=cv2.resize(crop112,(img_size,img_size))
            # save as uint8 for cache
            X_list.append(crop) # HWC BGR  uint8
            y_list.append(LABEL_MAP[label])
            if (ci+1)%500==0:
                print(f"  [crema cache] {ci+1}/{len(clips)}")
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, X=np.array(X_list,dtype=np.uint8), y=np.array(y_list,dtype=np.int64))
            print(f"[joint] CREMA cache saved {cache_path} N={len(y_list)}")
        self.cached_X=np.array(X_list,dtype=np.uint8) if X_list else np.zeros((0,img_size,img_size,3),dtype=np.uint8)
        self.cached_y=np.array(y_list,dtype=np.int64) if y_list else np.zeros((0,),dtype=np.int64)
        print(f"[joint] CREMA ready N={len(self.cached_y)}")

    def __len__(self):
        return len(self.cached_y) if hasattr(self,"cached_y") else 0
    def __getitem__(self,i):
        crop=self.cached_X[i] # HWC BGR uint8
        label=int(self.cached_y[i])
        # BGR -> RGB, to img_size already, normalize
        # crop is BGR HWC, convert to RGB and normalize
        rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb=(rgb/255.0-0.5)/0.5
        rgb=np.transpose(rgb,(2,0,1)) # 3xHxW
        return torch.from_numpy(rgb).float(), torch.tensor(label,dtype=torch.long)

class TinyMobileFER(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,32,3,stride=2,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32,64,3,stride=1,padding=1,groups=32), nn.Conv2d(64,64,1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,stride=2,padding=1,groups=64), nn.Conv2d(64,128,1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128,128,3,stride=2,padding=1,groups=128), nn.Conv2d(128,128,1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc=nn.Linear(128,num_classes)
    def forward(self,x):
        x=self.features(x)
        return self.fc(x.view(x.size(0),-1))

class LargeMobileFER(nn.Module):
    # ~300K params, better for 112, still <1MB
    def __init__(self, num_classes=6):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,32,3,stride=2,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), # 56/24
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), # 28/12
            nn.Conv2d(64,128,3,stride=1,padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128,128,3,stride=2,padding=1,groups=128), nn.Conv2d(128,128,1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), # 14/6
            nn.Conv2d(128,256,3,stride=1,padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256,256,3,stride=2,padding=1,groups=256), nn.Conv2d(256,256,1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), # 7/3
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc=nn.Sequential(nn.Dropout(0.2), nn.Linear(256,num_classes))
    def forward(self,x):
        x=self.features(x)
        return self.fc(x.view(x.size(0),-1))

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
                mask=yb==i
                per_t[i]+=mask.sum().item()
                per_c[i]+=((pred==yb)&mask).sum().item()
    acc=correct/total if total>0 else 0
    per_acc=[per_c[i]/per_t[i] if per_t[i]>0 else 0 for i in range(6)]
    return acc, per_acc, per_t

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--fer_dir", default="./data/kaggle_FER2013")
    ap.add_argument("--crema_dir", default="./data/crema-mp4")
    ap.add_argument("--out", default="./model_training/out/single_joint6.onnx")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img_size", type=int, default=48)
    ap.add_argument("--max_train", type=int, default=None, help="FER max train")
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--crema_max", type=int, default=2000, help="CREMA clips max for speed")
    ap.add_argument("--crema_cache", default="/tmp/crema_joint_cache.npz")
    ap.add_argument("--pad", type=float, default=0.35)
    ap.add_argument("--model", default="tiny", choices=["tiny","large"])
    args=ap.parse_args()

    if not HAS:
        print("need torch/cv2/ort")
        return
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[joint] device {device} img {args.img_size} epochs {args.epochs} batch {args.batch}")

    det_sess=load_detector()

    fer_train=FERDataset(args.fer_dir,"train", img_size=args.img_size, max_samples=args.max_train)
    fer_val=FERDataset(args.fer_dir,"validation", img_size=args.img_size, max_samples=args.max_val)
    crema_ds=CREMADataset(args.crema_dir, img_size=args.img_size, max_clips=args.crema_max, cache_path=args.crema_cache, det_sess=det_sess, use_detector=True, pad=args.pad)
    # Split CREMA into train/val actor-independent would be ideal, but for quick joint we just split 80/20 random
    # For now, use all CREMA as train and keep FER val as val; also create CREMA val split for reporting
    n_crema=len(crema_ds)
    if n_crema>0:
        n_val_c=int(n_crema*0.15)
        indices=list(range(n_crema))
        random.seed(1); random.shuffle(indices)
        val_idx=set(indices[:n_val_c])
        # Build subsets via indices
        crema_train_idx=[i for i in range(n_crema) if i not in val_idx]
        crema_val_idx=[i for i in val_idx]
        # Create subsets by wrapping
        class Subset(Dataset):
            def __init__(self, ds, idxs): self.ds=ds; self.idxs=idxs
            def __len__(self): return len(self.idxs)
            def __getitem__(self,i): return self.ds[self.idxs[i]]
        crema_train=Subset(crema_ds, crema_train_idx)
        crema_val=Subset(crema_ds, crema_val_idx)
        train_ds=ConcatDataset([fer_train, crema_train])
        # val is FER val + CREMA val
        val_ds=ConcatDataset([fer_val, crema_val])
        print(f"[joint] train {len(train_ds)} (FER {len(fer_train)} + CREMA train {len(crema_train)}) val {len(val_ds)} (FER {len(fer_val)} + CREMA val {len(crema_val)})")
    else:
        train_ds=fer_train
        val_ds=fer_val
        print(f"[joint] no CREMA, FER only train {len(train_ds)} val {len(val_ds)}")

    train_loader=DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader=DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    # also separate loaders for per-domain reporting
    fer_val_loader=DataLoader(fer_val, batch_size=args.batch, shuffle=False, num_workers=0)
    crema_val_loader=DataLoader(crema_val, batch_size=args.batch, shuffle=False, num_workers=0) if n_crema>0 else None

    ModelCls = LargeMobileFER if args.model=="large" else TinyMobileFER
    model=ModelCls(num_classes=6).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"[joint] model {ModelCls.__name__} {n_params} (~{n_params*4/1024:.1f}KB) img {args.img_size}")
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    crit=nn.CrossEntropyLoss()

    best_acc=0; best_state=None
    for epoch in range(args.epochs):
        model.train()
        tot=0; n=0; t0=time.time()
        for bi,(xb,yb) in enumerate(train_loader):
            xb,yb=xb.to(device), yb.to(device)
            logits=model(xb)
            loss=crit(logits,yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot+=loss.item()*len(yb); n+=len(yb)
            if bi==0 and epoch==0:
                print(f"  first batch {xb.shape} {time.time()-t0:.1f}s")
        acc, per_acc, per_t=evaluate(model, val_loader, device)
        fer_acc, fer_per, _=evaluate(model, fer_val_loader, device)
        crema_acc, crema_per, _=evaluate(model, crema_val_loader, device) if crema_val_loader else (0,[],[])
        print(f"epoch {epoch+1}/{args.epochs} loss {tot/n:.3f} val_joint {acc:.3f} (FER {fer_acc:.3f} CREMA {crema_acc:.3f}) per { [round(float(x),3) for x in per_acc]} {time.time()-t0:.1f}s")
        if acc > best_acc:
            best_acc=acc
            best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            dummy=torch.randn(1,3,args.img_size,args.img_size)
            torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["logits"], opset_version=11, dynamic_axes={"input":{0:"batch"}})
            print(f"  -> saved best {args.out} joint {acc:.3f} FER {fer_acc:.3f} CREMA {crema_acc:.3f} {os.path.getsize(args.out)} bytes", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    acc, per_acc, _=evaluate(model, val_loader, device)
    fer_acc, fer_per, _=evaluate(model, fer_val_loader, device)
    crema_acc, crema_per, _=evaluate(model, crema_val_loader, device) if crema_val_loader else (0,[],[])
    print(f"[joint] done best {best_acc:.3f} final joint {acc:.3f} FER {fer_acc:.3f} CREMA {crema_acc:.3f} per {[round(float(x),3) for x in per_acc]}")
    # Also compare to frozen single 45.6% CREMA actor
    out_json=Path(args.out).with_suffix(".json")
    out_json.write_text(json.dumps({
        "joint_val": round(float(acc),3),
        "fer_val": round(float(fer_acc),3),
        "crema_val": round(float(crema_acc),3),
        "per_cls": [round(float(x),3) for x in per_acc],
        "best": round(float(best_acc),3),
        "params": n_params,
        "frozen_crema_single_actor": 0.456,
        "model": f"TinyMobileFER 6-class {args.img_size} joint FER+CREMA"
    }, indent=2))
    print(f"[joint] wrote {out_json}")

if __name__=="__main__":
    main()
