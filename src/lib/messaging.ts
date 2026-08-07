// Typed message contracts passed between background / offscreen / content / popup
// via chrome.runtime.sendMessage. Every message carries a `type` discriminant.

import type { SessionEvent } from "./session";

export interface FaceExpression {
  /** Stable per-face id from FaceTracker, consistent across frames while the face stays tracked. */
  id: number;
  /** Bounding box in normalized [0,1] coordinates, relative to the captured frame. */
  box: { x: number; y: number; width: number; height: number };
  label: string;
  confidence: number;
  /**
   * Raw YuNet keypoints (right eye, left eye, nose, mouth corners), normalized [0,1].
   * Not smoothed by FaceTracker — dev-mode visualization should show exactly what the detector
   * output this frame, not the stabilized box.
   */
  keypoints: { x: number; y: number }[];
}

export type ExtensionMessage =
  | { type: "toggle-detection" }
  | { type: "get-status" }
  | {
      type: "start-capture";
      tabId: number;
      streamId: string;
      sessionId: string;
      confidenceThreshold: number;
      batterySaver: boolean;
      captureSource?: "tab" | "desktop";
      devMode?: boolean;
    }
  | { type: "dev-mode-update"; enabled: boolean }
  | { type: "capture-ready"; backend: "webgpu" | "wasm" }
  | { type: "stop-detection" }
  | { type: "detection-status"; running: boolean; sessionStartedAt?: number; error?: string; backend?: "webgpu" | "wasm" }
  | { type: "detection-error"; message: string; recoverable: boolean }
  | { type: "expression-results"; tabId: number; faces: FaceExpression[] }
  | { type: "debug-classifier-image"; tabId: number; dataUrl: string; label: string }
  // Sent from the offscreen document to the background service worker — chrome.storage
  // is inexplicably `undefined` when accessed directly from the offscreen document context
  // (confirmed: "TypeError: Cannot read properties of undefined (reading 'local')"), so
  // session-event writes are relayed through background instead of writing in place.
  | { type: "session-events"; sessionId: string; events: SessionEvent[] };

export function sendMessage(message: ExtensionMessage): Promise<unknown> {
  return chrome.runtime.sendMessage(message);
}
