// User-configurable preferences, shared between the popup (writer) and the content
// script (reader). Uses chrome.storage.sync so they round-trip across the user's
// signed-in Chrome instances, not just this device.

export type OverlayStyle = "label" | "emoji";

const OVERLAY_STYLE_KEY = "overlayStyle";
const DEFAULT_OVERLAY_STYLE: OverlayStyle = "label";

function isOverlayStyle(value: unknown): value is OverlayStyle {
  return value === "label" || value === "emoji";
}

export async function getOverlayStyle(): Promise<OverlayStyle> {
  const stored = await chrome.storage.sync.get(OVERLAY_STYLE_KEY);
  const value = stored[OVERLAY_STYLE_KEY];
  return isOverlayStyle(value) ? value : DEFAULT_OVERLAY_STYLE;
}

export function setOverlayStyle(style: OverlayStyle): Promise<void> {
  return chrome.storage.sync.set({ [OVERLAY_STYLE_KEY]: style });
}

/** Fires `onChange(style)` whenever the setting changes from another context (e.g. the popup). */
export function onOverlayStyleChange(onChange: (style: OverlayStyle) => void): void {
  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "sync") return;
    const change = changes[OVERLAY_STYLE_KEY];
    if (!change) return;
    if (isOverlayStyle(change.newValue)) onChange(change.newValue);
  });
}

// Dev mode: draws MediaPipe FaceDetector's raw keypoints (eyes, nose, mouth, ear
// tragions) on top of the overlay, for visually verifying what the detector sees.
const DEV_MODE_KEY = "devMode";

export async function getDevMode(): Promise<boolean> {
  const stored = await chrome.storage.sync.get(DEV_MODE_KEY);
  return stored[DEV_MODE_KEY] === true;
}

export function setDevMode(enabled: boolean): Promise<void> {
  return chrome.storage.sync.set({ [DEV_MODE_KEY]: enabled });
}

export function onDevModeChange(onChange: (enabled: boolean) => void): void {
  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "sync") return;
    const change = changes[DEV_MODE_KEY];
    if (!change) return;
    onChange(change.newValue === true);
  });
}
