# Model files (not checked in)

Two files load at runtime via `chrome.runtime.getURL("models/...")` and are not committed to the repo —
download both once and place them here:

```sh
curl -L -o public/models/facial_expression_recognition_mobilefacenet_2022july.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx

curl -L -o public/models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
```

- **`facial_expression_recognition_mobilefacenet_2022july.onnx`** — expression classifier, loaded by
  `src/lib/expression-model.ts`. Source: [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
  (7 classes: angry, disgust, fearful, happy, neutral, sad, surprised — see `expression-model.ts` for the exact
  preprocessing it expects).
- **`blaze_face_short_range.tflite`** — MediaPipe face detector, loaded by `src/offscreen/index.ts`. Has no npm
  distribution (unlike the WASM runtime itself, which comes from the `@mediapipe/tasks-vision` package and is
  copied in by `vite.config.ts`), so it's downloaded separately.
