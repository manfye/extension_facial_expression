// User-configurable preferences, shared between the popup (writer) and the content
// script (reader). Uses chrome.storage.sync so they round-trip across the user's
// signed-in Chrome instances, not just this device.

export type OverlayStyle = "label" | "emoji" | "animated";
export type RetentionDays = 7 | 30 | 90 | 0;

const OVERLAY_STYLE_KEY = "overlayStyle";
const DEFAULT_OVERLAY_STYLE: OverlayStyle = "animated";
const CONFIDENCE_THRESHOLD_KEY = "confidenceThreshold";
const DEFAULT_CONFIDENCE_THRESHOLD = 0.45;
const RETENTION_DAYS_KEY = "retentionDays";
const DEFAULT_RETENTION_DAYS: RetentionDays = 30;
const PRIVACY_ACKNOWLEDGED_KEY = "privacyAcknowledged";
const BATTERY_SAVER_KEY = "batterySaver";

function isOverlayStyle(value: unknown): value is OverlayStyle {
  return value === "label" || value === "emoji" || value === "animated";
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

// Dev mode: draws YuNet's raw 5-point keypoints (eyes, nose, mouth corners) on top
// of the overlay, for visually verifying what the detector sees.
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

export async function getConfidenceThreshold(): Promise<number> {
  const stored = await chrome.storage.sync.get(CONFIDENCE_THRESHOLD_KEY);
  const value = stored[CONFIDENCE_THRESHOLD_KEY];
  return typeof value === "number" && value >= 0.2 && value <= 0.9 ? value : DEFAULT_CONFIDENCE_THRESHOLD;
}

export function setConfidenceThreshold(value: number): Promise<void> {
  return chrome.storage.sync.set({ [CONFIDENCE_THRESHOLD_KEY]: Math.min(0.9, Math.max(0.2, value)) });
}

export async function getRetentionDays(): Promise<RetentionDays> {
  const stored = await chrome.storage.sync.get(RETENTION_DAYS_KEY);
  const value = stored[RETENTION_DAYS_KEY];
  return value === 7 || value === 30 || value === 90 || value === 0 ? value : DEFAULT_RETENTION_DAYS;
}

export function setRetentionDays(value: RetentionDays): Promise<void> {
  return chrome.storage.sync.set({ [RETENTION_DAYS_KEY]: value });
}

export async function getBatterySaver(): Promise<boolean> {
  const stored = await chrome.storage.sync.get(BATTERY_SAVER_KEY);
  return stored[BATTERY_SAVER_KEY] === true;
}

export function setBatterySaver(enabled: boolean): Promise<void> {
  return chrome.storage.sync.set({ [BATTERY_SAVER_KEY]: enabled });
}

export async function getPrivacyAcknowledged(): Promise<boolean> {
  const stored = await chrome.storage.local.get(PRIVACY_ACKNOWLEDGED_KEY);
  return stored[PRIVACY_ACKNOWLEDGED_KEY] === true;
}

export function setPrivacyAcknowledged(value: boolean): Promise<void> {
  return chrome.storage.local.set({ [PRIVACY_ACKNOWLEDGED_KEY]: value });
}
