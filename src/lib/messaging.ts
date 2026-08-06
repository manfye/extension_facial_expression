// Typed message contracts passed between background / offscreen / content / popup
// via chrome.runtime.sendMessage. Every message carries a `type` discriminant.

export interface FaceExpression {
  /** Stable per-face id from FaceTracker, consistent across frames while the face stays tracked. */
  id: number;
  /** Bounding box in normalized [0,1] coordinates, relative to the captured frame. */
  box: { x: number; y: number; width: number; height: number };
  label: string;
  confidence: number;
  /**
   * Raw MediaPipe FaceDetector keypoints (eyes, nose, mouth, ear tragions), normalized [0,1].
   * Not smoothed by FaceTracker — dev-mode visualization should show exactly what the detector
   * output this frame, not the stabilized box.
   */
  keypoints: { x: number; y: number }[];
}

export type ExtensionMessage =
  | { type: "toggle-detection" }
  | { type: "get-status" }
  | { type: "start-capture"; tabId: number; streamId: string; sessionId: string }
  | { type: "stop-detection" }
  | { type: "detection-status"; running: boolean; sessionStartedAt?: number }
  | { type: "expression-results"; tabId: number; faces: FaceExpression[] };

export function sendMessage(message: ExtensionMessage): Promise<unknown> {
  return chrome.runtime.sendMessage(message);
}
