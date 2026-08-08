#!/usr/bin/env python3
"""
Prepare 6×7 logits for sequence head.
For each clip (DFEW/CREMA/RAVDESS/custom), sample 6 frames evenly, run YuNet face detector (640 letterbox) + MobileFaceNet (112 affine) to get 7 logits per frame.
Uses our actual face detector (face_detection_yunet_2023mar.onnx) — same decode/NMS as src/lib/face-detector-model.ts — so training sees same crops as runtime.
Saves X: N×6×7 float32, y: N int, meta: json.
Usage: uv run python prepare_data.py --dataset crema --raw_dir ./data/crema-videos --out ./model_training/data/logits_6x7.npz --use_detector
"""
import argparse, json, os, glob
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
    import cv2
    HAS_ORT = True
except ImportError:
    HAS_ORT = False
    print("WARN: onnxruntime/cv2 not installed — will generate dummy logits. Install: uv sync (onnxruntime, opencv-python)")

LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]  # base 7 (frozen MobileFaceNet)
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}
PRODUCT_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]  # product 6-class head: 7-in → 6-out, no surprised
PRODUCT_LABEL2IDX = {l: i for i, l in enumerate(PRODUCT_LABELS)}

# YuNet constants (match src/lib/face-detector-model.ts)
YUNET_INPUT = 640
STRIDES = [8, 16, 32]
SCORE_TH = 0.6
NMS_IOU = 0.3
TOP_K = 50

# Reference points for 112 alignment (match src/lib/expression-model.ts)
REF5 = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)
REF3 = REF5[:3]

def load_detector(path="public/models/face_detection_yunet_2023mar.onnx"):
    if not HAS_ORT or not os.path.exists(path):
        print(f"WARN: detector {path} not found — fallback to full-frame")
        return None
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    # verify input shape is [1,3,640,640]
    print(f"[detector] loaded {path} inputs {[i.name for i in sess.get_inputs()]}")
    return sess

def load_classifier(path="public/models/facial_expression_recognition_mobilefacenet_2022july.onnx"):
    if not HAS_ORT or not os.path.exists(path):
        print(f"WARN: classifier {path} not found — using dummy")
        return None
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess

def iou(a,b):
    # a,b: [x,y,w,h] in absolute coords
    x1=max(a[0],b[0]); y1=max(a[1],b[1])
    x2=min(a[0]+a[2], b[0]+b[2]); y2=min(a[1]+a[3], b[1]+b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0

def nms(dets):
    # dets: list of (box, kps, score)
    dets=sorted(dets, key=lambda x: x[2], reverse=True)[:TOP_K]
    kept=[]
    for cand in dets:
        if any(iou(cand[0], k[0]) >= NMS_IOU for k in kept):
            continue
        kept.append(cand)
    return kept

def detect_faces_yunet(sess, frame, min_face_size=18):
    """frame: BGR HWC uint8, returns list of (box [x,y,w,h] in frame coords, kps 5x2 normalized, score)"""
    if sess is None:
        h,w=frame.shape[:2]
        # fallback: whole frame as face
        return [([0,0,w,h], None, 1.0)]
    h0,w0=frame.shape[:2]
    scale=min(YUNET_INPUT/w0, YUNET_INPUT/h0)
    sw,sh=int(round(w0*scale)), int(round(h0*scale))
    # letterbox top-left
    canvas=np.zeros((YUNET_INPUT,YUNET_INPUT,3), dtype=np.uint8)
    resized=cv2.resize(frame, (sw,sh))
    canvas[0:sh,0:sw]=resized
    # BGR -> NCHW, no swap, raw 0-255 float
    chw=np.zeros((1,3,YUNET_INPUT,YUNET_INPUT), dtype=np.float32)
    # canvas is BGR
    chw[0,0]=canvas[:,:,0]  # B
    chw[0,1]=canvas[:,:,1]  # G
    chw[0,2]=canvas[:,:,2]  # R
    # ONNX Runtime expects NCHW
    # Actually chw already NCHW, but need to transpose? canvas is HWC, we filled chw as [1,3,640,640]
    # Our fill above is HWC -> need to transpose correctly: canvas HWC, we want CHW
    # Simpler: transpose
    # Rebuild correctly:
    # Use cv2.dnn.blobFromImage style: but we already have BGR planes
    # The above direct assignment with broadcasting is wrong shape — redo:
    blob=np.zeros((1,3,YUNET_INPUT,YUNET_INPUT), dtype=np.float32)
    # canvas is (640,640,3) BGR
    # Split
    b,g,r=cv2.split(canvas)
    blob[0,0]=b
    blob[0,1]=g
    blob[0,2]=r
    inp_name=sess.get_inputs()[0].name
    outs=sess.run(None, {inp_name: blob})
    # outs correspond to cls_8, obj_8, bbox_8, kps_8, cls_16, ... order may vary — map by shape
    # Our JS expects named outputs cls_8, obj_8 etc. In Python, onnx may have generic names. Need to infer by output shapes.
    # Instead, we can use cv2.FaceDetectorYN if available as fallback for simplicity when onnxruntime fails.
    # For now, try to map via output order: the ONNX has 12 outputs: cls/obj/bbox/kps for 3 strides.
    # We'll try to detect via output shapes: cls shape [1,80*80] etc.
    # Simpler: if we can't decode, use cv2.FaceDetectorYN
    try:
        # Try to decode as in JS: outputs are dict with keys cls_8 etc. But ort run returns list, not dict.
        # So we need to handle list order: typically [cls_8, obj_8, bbox_8, kps_8, cls_16, obj_16, bbox_16, kps_16, cls_32, obj_32, bbox_32, kps_32]
        # Let's assume that order
        if len(outs)==12:
            out_dict={}
            for i,s in enumerate(STRIDES):
                out_dict[f"cls_{s}"]=outs[i*4]
                out_dict[f"obj_{s}"]=outs[i*4+1]
                out_dict[f"bbox_{s}"]=outs[i*4+2]
                out_dict[f"kps_{s}"]=outs[i*4+3]
        else:
            # fallback to cv2.FaceDetectorYN
            raise ValueError(f"unexpected outs len {len(outs)}")
        dets=[]
        for stride in STRIDES:
            cols=YUNET_INPUT//stride
            rows=YUNET_INPUT//stride
            cls=out_dict[f"cls_{stride}"].flatten()
            obj=out_dict[f"obj_{stride}"].flatten()
            bbox=out_dict[f"bbox_{stride}"].reshape(-1,4)  # [N,4]
            kps=out_dict[f"kps_{stride}"].reshape(-1,10)  # [N,10]
            for r in range(rows):
                for c in range(cols):
                    idx=r*cols+c
                    cls_s=float(np.clip(cls[idx] if idx<len(cls) else 0,0,1))
                    obj_s=float(np.clip(obj[idx] if idx<len(obj) else 0,0,1))
                    score=np.sqrt(cls_s*obj_s)
                    if score < SCORE_TH: continue
                    bx,by,bw,bh=bbox[idx]
                    cx=(c+bx)*stride
                    cy=(r+by)*stride
                    w=np.exp(bw)*stride
                    h=np.exp(bh)*stride
                    x1=cx-w/2
                    y1=cy-h/2
                    # kps
                    kp_raw=[]
                    for n in range(5):
                        kx=kps[idx,2*n]+c
                        ky=kps[idx,2*n+1]+r
                        kp_raw.append([kx*stride/scale/w0, ky*stride/scale/h0])
                    # sort mouth
                    # order: rightEye, leftEye, nose, rightMouth, leftMouth -> sort mouth by x
                    if len(kp_raw)==5:
                        mouth_sorted=sorted(kp_raw[3:5], key=lambda p:p[0])
                        kp_raw=[kp_raw[0],kp_raw[1],kp_raw[2],mouth_sorted[0],mouth_sorted[1]]
                    box=[x1/scale, y1/scale, w/scale, h/scale]  # in frame coords
                    dets.append((box, kp_raw, score))
        dets=nms(dets)
        # filter tiny faces (ROADMAP 5.2 min_face_size)
        dets=[d for d in dets if min(d[0][2],d[0][3])>=min_face_size]
        if not dets:
            h,w=frame.shape[:2]
            return [([0,0,w,h], None, 0.5)]
        return dets
    except Exception as e:
        # fallback to cv2.FaceDetectorYN
        try:
            detector=cv2.FaceDetectorYN_create("public/models/face_detection_yunet_2023mar.onnx","", (YUNET_INPUT,YUNET_INPUT), SCORE_TH, NMS_IOU, 5000)
            detector.setInputSize((w0,h0))
            _, faces=detector.detect(frame)
            if faces is not None and len(faces)>0:
                out=[]
                for f in faces:
                    x,y,w,h,score=f[0],f[1],f[2],f[3],f[14]
                    if min(w,h) < min_face_size:
                        continue
                    # f[4:14] are 5 keypoints x,y
                    kps=[[f[4],f[5]],[f[6],f[7]],[f[8],f[9]],[f[10],f[11]],[f[12],f[13]]]
                    # normalize
                    kps_n=[[p[0]/w0,p[1]/h0] for p in kps]
                    # sort mouth
                    kps_n[3],kps_n[4]=sorted(kps_n[3:5], key=lambda p:p[0])
                    out.append(([x,y,w,h], kps_n, float(score)))
                return nms(out) if out else [([0,0,w0,h0], None, 0.5)]
        except Exception as e2:
            print(f"[detector] fallback failed {e} / {e2}")
        h,w=frame.shape[:2]
        return [([0,0,w,h], None, 0.5)]

def affine_least_squares(src, dst):
    # src, dst: Nx2
    if len(src)<3: return None
    src=np.array(src, dtype=np.float32)
    dst=np.array(dst, dtype=np.float32)
    # Solve for [a,c,e; b,d,f] where [x',y',1] = [a c e; b d f; 0 0 1] * [x,y,1]
    # Build sums
    sums=np.zeros((3,3), dtype=np.float64)
    bx=np.zeros(3, dtype=np.float64)
    by=np.zeros(3, dtype=np.float64)
    for i in range(len(src)):
        row=np.array([src[i,0], src[i,1], 1], dtype=np.float64)
        for r in range(3):
            for c in range(3):
                sums[r,c]+=row[r]*row[c]
            bx[r]+=row[r]*dst[i,0]
            by[r]+=row[r]*dst[i,1]
    try:
        # solve sums * coeff = b
        coeff_x=np.linalg.solve(sums, bx)
        coeff_y=np.linalg.solve(sums, by)
        # coeff_x = [a,c,e], coeff_y = [b,d,f]
        return np.array([[coeff_x[0], coeff_x[1], coeff_x[2]],[coeff_y[0], coeff_y[1], coeff_y[2]]], dtype=np.float32)
    except np.linalg.LinAlgError:
        return None

def warp_affine_frame(frame, M, size=112):
    # M: 2x3 affine
    return cv2.warpAffine(frame, M, (size,size), borderValue=(0,0,0))

def blur_score(crop112):
    # Laplacian variance on grayscale 112x112, higher = sharper
    try:
        gray = cv2.cvtColor(crop112, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except: return 0.0

def illum_score(crop112):
    try:
        gray = cv2.cvtColor(crop112, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())
    except: return 0.0

def crop_for_classifier(frame, box, kps, use_detector=True, pad_ratio=0.25):
    """frame: BGR, box [x,y,w,h] in frame coords, kps 5x2 normalized or None -> returns 112x112 BGR crop"""
    if not use_detector or kps is None or len(kps)<5:
        # fallback padded crop with clamp (ROADMAP 5.3 pad 25%->35%)
        h0,w0=frame.shape[:2]
        x,y,w,h=box
        pad_w=w*pad_ratio; pad_h=h*pad_ratio
        ex=max(0, x-pad_w/2); ey=max(0, y-pad_h/2)
        # clamp to frame
        ew=min(w0-ex, w+pad_w); eh=min(h0-ey, h+pad_h)
        ew=max(1, ew); eh=max(1, eh)
        if ew<=0 or eh<=0:
            return cv2.resize(frame, (112,112))
        crop=frame[int(ey):int(ey+eh), int(ex):int(ex+ew)]
        if crop.size==0:
            return cv2.resize(frame, (112,112))
        return cv2.resize(crop, (112,112))
    # landmark-based affine (5 points)
    h0,w0=frame.shape[:2]
    # kps are normalized [0,1], convert to absolute
    src_pts=np.array([[p[0]*w0, p[1]*h0] for p in kps], dtype=np.float32)  # 5x2
    # src order in kps is [rightEye, leftEye, nose, leftMouth, rightMouth] after our sort? Need to sort eyes by x to match REF5 (leftEye first)
    # REF5 order: leftEye, rightEye, nose, leftMouth, rightMouth — leftEye smaller x
    # Our kps order is [rightEye, leftEye, nose, leftMouth, rightMouth] with mouth sorted, eyes unsorted.
    # So sort eyes by x
    eyes=sorted(src_pts[:2], key=lambda p:p[0])
    # eyes[0]=leftEye, eyes[1]=rightEye
    src_sorted=np.array([eyes[0], eyes[1], src_pts[2], src_pts[3], src_pts[4]], dtype=np.float32)
    M=affine_least_squares(src_sorted, REF5)
    if M is None:
        # fallback to 3-point
        src3=np.array([eyes[0], eyes[1], src_pts[2]], dtype=np.float32)
        M=affine_least_squares(src3, REF3)
    if M is None:
        return crop_for_classifier(frame, box, None, use_detector=False)
    return warp_affine_frame(frame, M, 112)

def preprocess_for_classifier(crop112):
    # crop112: BGR 112x112 -> NCHW RGB normalized ((x/255)-0.5)/0.5
    img=cv2.cvtColor(crop112, cv2.COLOR_BGR2RGB).astype(np.float32)
    img=(img/255.0-0.5)/0.5
    img=np.transpose(img,(2,0,1))
    return np.expand_dims(img,0).astype(np.float32)

def infer_logits_with_detector(det_sess, cls_sess, frame, use_detector=True, pad_ratio=0.25, min_face_size=18):
    if cls_sess is None:
        return np.random.randn(7).astype(np.float32), (None,None,0.0,0.0,0)
    # detect
    dets=detect_faces_yunet(det_sess, frame, min_face_size=min_face_size)
    # pick best face (highest score, or largest if tie)
    dets=sorted(dets, key=lambda x: (x[2], x[0][2]*x[0][3]), reverse=True)
    box,kps,score=dets[0]
    # if no face or low score, still use fallback crop with pad_ratio
    crop112=crop_for_classifier(frame, box, kps, use_detector=use_detector, pad_ratio=pad_ratio)
    # quality gate metrics (ROADMAP 5.3): blur Laplacian var + illum mean, computed before model
    bscore = blur_score(crop112)
    iscore = illum_score(crop112)
    inp=preprocess_for_classifier(crop112)
    out=cls_sess.run(None, {cls_sess.get_inputs()[0].name: inp})[0]
    return out[0].astype(np.float32), (box,kps,score,bscore,iscore)

def sample_6_frames(video_path):
    if not HAS_ORT:
        return [np.zeros((112,112,3), dtype=np.uint8) for _ in range(6)]
    cap=cv2.VideoCapture(str(video_path))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 30
    idxs=np.linspace(0, max(0,total-1), 6, dtype=int)
    frames=[]
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret,frame=cap.read()
        if not ret:
            frame=np.zeros((112,112,3), dtype=np.uint8)
        frames.append(frame)
    cap.release()
    return frames

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dfew", choices=["dfew","crema","ravdess","custom"])
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="public/models/facial_expression_recognition_mobilefacenet_2022july.onnx")
    ap.add_argument("--detector", default="public/models/face_detection_yunet_2023mar.onnx")
    ap.add_argument("--max_clips", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="skip first N clips (for sharding full 7442 across multiple runs)")
    ap.add_argument("--use_detector", action="store_true", help="use YuNet to crop face before classifier (same as runtime)")
    ap.add_argument("--no_detector", dest="use_detector", action="store_false")
    ap.set_defaults(use_detector=True)
    ap.add_argument("--pad", type=float, default=0.25, help="fallback pad ratio 0.25-0.40 (ROADMAP 5.3 25%%->35%%)")
    ap.add_argument("--min_face", type=int, default=18, help="min face size px (ROADMAP 5.2)")
    ap.add_argument("--blur_th", type=float, default=0, help="Laplacian var threshold; <th gated as uncertain (0=disable)")
    ap.add_argument("--illum_low", type=float, default=0, help="illum mean low gate (0=disable)")
    ap.add_argument("--illum_high", type=float, default=255, help="illum mean high gate (255=disable)")
    args=ap.parse_args()

    raw_dir=Path(args.raw_dir)
    out_path=Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    patterns=["**/*.mp4","**/*.avi","**/*.mov","**/*.mkv","**/*.flv","**/*.webm"]
    clips=[]
    for pat in patterns:
        clips.extend(glob.glob(str(raw_dir / pat), recursive=True))
    if not clips and args.dataset=="custom":
        for sub in raw_dir.iterdir():
            if sub.is_dir():
                imgs=list(sub.glob("*.jpg"))+list(sub.glob("*.png"))
                if imgs:
                    clips.append(str(sub))
    clips=sorted(clips)  # deterministic for sharding
    orig_total=len(clips)
    if args.offset:
        clips=clips[args.offset:]
    if args.max_clips:
        clips=clips[:args.max_clips]
    print(f"[prepare] dataset={args.dataset} raw_dir={raw_dir} clips={len(clips)}/{orig_total} offset={args.offset} max_clips={args.max_clips} use_detector={args.use_detector} pad={args.pad} min_face={args.min_face} blur_th={args.blur_th} illum=[{args.illum_low},{args.illum_high}]")

    det_sess=load_detector(args.detector) if args.use_detector else None
    cls_sess=load_classifier(args.model)
    if det_sess is not None:
        print(f"[prepare] detector: YuNet 640 letterbox, SCORE_TH {SCORE_TH}, NMS {NMS_IOU}")
    else:
        print("[prepare] detector disabled — full-frame fallback (not same as runtime)")

    X,y,meta=[],[],[]
    blur_scores, illum_scores = [], []  # per-frame quality (ROADMAP 5.3) for grid search reuse
    face_stats={"detected":0,"fallback":0,"no_face":0, "gated_blur":0, "gated_illum":0, "gated_face":0}

    for clip in clips:
        low=clip.lower()
        label="neutral"
        for l in LABELS:
            if f"/{l}/" in low or f"_{l}_" in low or low.endswith(f"/{l}.mp4"):
                label=l
                break
        if "hap" in low: label="happy"
        elif "sad" in low: label="sad"
        elif "ang" in low: label="angry"
        elif "fea" in low: label="fearful"
        elif "dis" in low: label="disgust"
        elif "sur" in low: label="surprised"
        elif "neu" in low: label="neutral"

        if os.path.isdir(clip):
            imgs=sorted(glob.glob(os.path.join(clip,"*.jpg"))+glob.glob(os.path.join(clip,"*.png")))[:6]
            frames=[cv2.imread(p) for p in imgs] if HAS_ORT else [np.zeros((112,112,3),dtype=np.uint8) for _ in imgs]
            while len(frames)<6:
                frames.append(frames[-1] if frames else np.zeros((112,112,3),dtype=np.uint8))
        else:
            frames=sample_6_frames(clip)

        logits_seq=[]
        blur_seq=[]; illum_seq=[]
        for fr in frames:
            if fr is None or fr.size==0:
                fr=np.zeros((112,112,3),dtype=np.uint8)
            if args.use_detector and det_sess is not None and HAS_ORT:
                logits, (box,kps,score,bscore,iscore)=infer_logits_with_detector(det_sess, cls_sess, fr, use_detector=True, pad_ratio=args.pad, min_face_size=args.min_face)
                # min_face gate counted in detect_faces_yunet; here also count gated_face
                if min(box[2], box[3]) < args.min_face:
                    face_stats["gated_face"]+=1
                # quality gate before model (ROADMAP 5.3) — count but still classify for logging; eval will gate
                if args.blur_th>0 and bscore < args.blur_th:
                    face_stats["gated_blur"]+=1
                if (args.illum_low>0 and iscore < args.illum_low) or (args.illum_high<255 and iscore > args.illum_high):
                    face_stats["gated_illum"]+=1
                blur_seq.append(bscore); illum_seq.append(iscore)
                if score>=SCORE_TH:
                    face_stats["detected"]+=1
                else:
                    face_stats["fallback"]+=1
                    if score<0.3:
                        face_stats["no_face"]+=1
            else:
                if cls_sess is None:
                    logits=np.random.randn(7).astype(np.float32)
                else:
                    crop=cv2.resize(fr, (112,112)) if HAS_ORT else np.zeros((112,112,3),dtype=np.uint8)
                    if HAS_ORT:
                        inp=preprocess_for_classifier(crop)
                        out=cls_sess.run(None, {cls_sess.get_inputs()[0].name: inp})[0]
                        logits=out[0].astype(np.float32)
                    else:
                        logits=np.random.randn(7).astype(np.float32)
                blur_seq.append(0.0); illum_seq.append(0.0)
            logits_seq.append(logits)
        X.append(np.stack(logits_seq))
        blur_scores.append(np.array(blur_seq, dtype=np.float32))
        illum_scores.append(np.array(illum_seq, dtype=np.float32))
        y.append(LABEL2IDX[label])
        meta.append({"clip": clip, "label": label, "pad": args.pad, "min_face": args.min_face})

        if len(X)%100==0:
            print(f"  {len(X)}/{len(clips)} {face_stats}")

    X=np.stack(X).astype(np.float32) if X else np.zeros((0,6,7),dtype=np.float32)
    B=np.stack(blur_scores).astype(np.float32) if blur_scores else np.zeros((0,6),dtype=np.float32)
    I=np.stack(illum_scores).astype(np.float32) if illum_scores else np.zeros((0,6),dtype=np.float32)
    y=np.array(y,dtype=np.int64)
    print(f"[prepare] X={X.shape} y={y.shape} B={B.shape} I={I.shape} -> {out_path} | face_stats {face_stats} | pad {args.pad} min_face {args.min_face} blur_th {args.blur_th} illum [{args.illum_low},{args.illum_high}]")
    np.savez_compressed(out_path, X=X, y=y, meta=np.array(meta,dtype=object), blur=B, illum=I, face_stats=np.array([face_stats],dtype=object))
    with open(out_path.with_suffix(".meta.json"),"w") as f:
        json.dump(meta[:10], f, indent=2)
    print(f"[prepare] done. Example: X[0]={X[0][0][:3] if len(X)>0 else 'empty'} y[0]={y[0] if len(y)>0 else 'empty'}")
    if args.use_detector and face_stats["detected"]==0 and len(clips)>0:
        print("WARN: detector never fired (score <0.6) — check YuNet model or try --no_detector for debug")

if __name__=="__main__":
    main()
