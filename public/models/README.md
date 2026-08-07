# Model files

Three files load at runtime via `chrome.runtime.getURL("models/...")` and are downloaded from their
upstream model repositories (the third is optional, lazy-loaded only for re-ID):

```sh
curl -L -o public/models/facial_expression_recognition_mobilefacenet_2022july.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx

curl -L -o public/models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

# Optional — on-demand re-identification (only when IoU is ambiguous, e.g. face returns after gap)
curl -L -o public/models/face_recognition_sface_2021dec.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

- **`facial_expression_recognition_mobilefacenet_2022july.onnx`** — expression classifier, loaded by
  `src/lib/expression-model.ts`. Source: [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
  (7 classes: angry, disgust, fearful, happy, neutral, sad, surprised — see `expression-model.ts` for the exact
  preprocessing it expects).
- **`face_detection_yunet_2023mar.onnx`** — face detector, loaded by `src/lib/face-detector-model.ts`.
  Source: [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
  Outputs a bounding box plus 5-point landmarks (eyes, nose, mouth corners) per face. Replaced an earlier
  MediaPipe BlazeFace/FaceLandmarker pipeline, which struggled to detect faces reliably; see
  `face-detector-model.ts` for why every frame must be letterboxed to exactly 640x640 before inference —
  the exported graph does not accept other input shapes through ONNX Runtime, even though OpenCV's own
  `cv.FaceDetectorYN` wrapper can feed it arbitrary resolutions.
