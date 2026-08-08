import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import {
  getConfidenceThreshold,
  getBatterySaver,
  getDevMode,
  getOverlayStyle,
  getPrivacyAcknowledged,
  getRetentionDays,
  setConfidenceThreshold,
  setBatterySaver,
  setDevMode,
  setOverlayStyle,
  setPrivacyAcknowledged,
  setRetentionDays,
  type OverlayStyle,
  type RetentionDays,
} from "../lib/settings";
import { deleteAllSessions } from "../lib/session";

const toggleButton = document.getElementById("toggle") as HTMLButtonElement;
const statusEl = document.getElementById("status") as HTMLParagraphElement;
const statusDot = document.getElementById("status-dot") as HTMLSpanElement;
const overlayStyleSelect = document.getElementById("overlay-style") as HTMLSelectElement;
const devModeCheckbox = document.getElementById("dev-mode") as HTMLInputElement | null;
const batterySaverCheckbox = document.getElementById("battery-saver") as HTMLInputElement | null;
const historyLink = document.getElementById("history-link") as HTMLAnchorElement;
const privacyCard = document.getElementById("privacy-card") as HTMLElement;
const privacyAcknowledge = document.getElementById("privacy-acknowledge") as HTMLButtonElement;
const onboardingCard = document.getElementById("onboarding-card") as HTMLElement;
const onboardingDismiss = document.getElementById("onboarding-dismiss") as HTMLButtonElement;
const videoHint = document.getElementById("video-hint") as HTMLParagraphElement;
const liveLine = document.getElementById("live-line") as HTMLDivElement;
const livePreview = document.getElementById("live-preview") as HTMLDivElement;
const liveEmoji = document.getElementById("live-emoji") as HTMLDivElement;
const liveLabel = document.getElementById("live-label") as HTMLDivElement;
const liveConf = document.getElementById("live-conf") as HTMLDivElement;
const confidenceInput = document.getElementById("confidence-threshold") as HTMLInputElement | null;
const confidenceValue = document.getElementById("confidence-value") as HTMLSpanElement | null;
const retentionSelect = document.getElementById("retention-days") as HTMLSelectElement | null;
const deleteHistory = document.getElementById("delete-history") as HTMLButtonElement;
const openSettings = document.getElementById("open-settings") as HTMLAnchorElement | null;

let timerHandle: ReturnType<typeof setInterval> | null = null;

function formatElapsed(startedAt: number): string {
  const totalSeconds = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

function updateConfidenceLabel(): void {
  confidenceValue.textContent = `${confidenceInput.value}%`;
}

function renderLive(faces: FaceExpression[] | undefined): void {
  if (!faces || faces.length === 0) {
    liveLine.style.display = "none";
    liveLine.classList.remove("show");
    liveLine.textContent = "";
    livePreview.classList.remove("show");
    return;
  }
  const primary = faces[0]!;
  // emoji via same helper as content — inline map to avoid extra import
  const emojiMap: Record<string, string> = {
    angry: "😠",
    disgust: "🤢",
    fearful: "😨",
    happy: "😄",
    neutral: "😐",
    sad: "😢",
    surprised: "😲",
    uncertain: "❓",
  };
  liveEmoji.textContent = emojiMap[primary.label] ?? "🙂";
  liveLabel.textContent = primary.label;
  liveConf.textContent = `${Math.round(primary.confidence * 100)}%` + (faces.length > 1 ? ` · +${faces.length - 1} more` : "");
  livePreview.classList.add("show");
  liveLine.textContent = faces.map((f) => `${f.label} (${Math.round(f.confidence * 100)}%)`).join(" · ");
  liveLine.classList.add("show");
  liveLine.style.display = "block";
}

function render(running: boolean, sessionStartedAt?: number, error?: string, backend?: "webgpu" | "wasm"): void {
  toggleButton.innerHTML = running ? "■ Stop detection" : "<span>▶</span> Start detection";
  toggleButton.classList.toggle("running", running);
  statusDot.classList.toggle("running", running);

  if (timerHandle !== null) {
    clearInterval(timerHandle);
    timerHandle = null;
  }

  if (running && sessionStartedAt !== undefined) {
    const update = () => {
      const backendLabel = backend === "webgpu" ? " · GPU" : backend === "wasm" ? " · CPU" : "";
      statusEl.textContent = `Detecting… ${formatElapsed(sessionStartedAt)}${backendLabel}`;
    };
    update();
    timerHandle = setInterval(update, 1000);
  } else {
    statusEl.textContent = error ? `Error: ${error}` : "Idle";
    renderLive(undefined);
  }
}

async function refreshStatus(): Promise<void> {
  const response = (await chrome.runtime.sendMessage({ type: "get-status" } satisfies ExtensionMessage)) as
    | ExtensionMessage
    | undefined;
  if (response?.type === "detection-status") {
    render(response.running, response.sessionStartedAt, response.error, response.backend);
  } else if (response?.type === "detection-error") {
    render(false, undefined, response.message);
  } else {
    render(false);
  }
}

function isAutoAllowedUrl(url: string): boolean {
  try {
    const { hostname } = new URL(url);
    return (
      hostname === "meet.google.com" ||
      hostname.endsWith(".zoom.us") ||
      hostname === "teams.live.com" ||
      hostname === "teams.microsoft.com" ||
      hostname.endsWith(".whereby.com") ||
      hostname.endsWith(".webex.com") ||
      hostname === "www.youtube.com" ||
      hostname.endsWith(".youtube.com")
    );
  } catch {
    return false;
  }
}

function toOriginPattern(url: string): string | null {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return `${parsed.origin}/*`;
  } catch {
    return null;
  }
}

async function ensureOptionalPermissionForActiveTab(): Promise<void> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.url) return;
  if (isAutoAllowedUrl(tab.url)) return;
  const pattern = toOriginPattern(tab.url);
  if (!pattern) return;
  // Request directly — if already granted, Chrome resolves true without prompting,
  // avoiding extra contains() round-trips that break the user-gesture window.
  const granted = await chrome.permissions.request({ origins: [pattern] });
  if (!granted) throw new Error("Permission denied for this site. Allow access to overlay expressions here.");
  // If permission was already granted, request() returns true without a prompt and no reload needed.
  // Only throw reload error when we actually had to grant (detected by checking contains afterwards would be racy,
  // so we check if a prompt was needed via the fact that we just requested — Chrome doesn't tell us,
  // so we probe: if tab still has no content-script, the next Start will still need reload; we optimistically
  // require reload only when the tab had no prior grant. Simplify: if we got here, permission now exists,
  // but content-script may still need reload — try a lightweight probe, else ask reload.
  try {
    const probe = await chrome.tabs.sendMessage(tab.id!, { type: "expression-results", tabId: tab.id!, faces: [] }).catch(() => null);
    // If probe succeeded (no throw), content-script already present — no reload needed
    if (probe !== null) return;
  } catch (_e) {
    void _e;
  }
  throw new Error("Permission granted — please reload this page and click Start again.");
}

toggleButton.addEventListener("click", async () => {
  toggleButton.disabled = true;
  if (!toggleButton.classList.contains("running")) statusEl.textContent = "Starting on-device models…";
  try {
    // Request optional host permission up-front from popup gesture context.
    const activeTabIdCheck = await chrome.storage.session.get("activeTabId");
    const isRunning = typeof activeTabIdCheck["activeTabId"] === "number";
    if (!isRunning) {
      await ensureOptionalPermissionForActiveTab();
    }
    const response = (await chrome.runtime.sendMessage({
      type: "toggle-detection",
    } satisfies ExtensionMessage)) as ExtensionMessage | undefined;
    if (response?.type === "detection-status") {
      render(response.running, response.sessionStartedAt, response.error, response.backend);
    } else if (response?.type === "detection-error") {
      render(false, undefined, response.message);
    } else {
      render(false, undefined, "No response from the extension.");
    }
  } catch (error) {
    render(false, undefined, error instanceof Error ? error.message : "Capture failed.");
  } finally {
    toggleButton.disabled = false;
  }
});

privacyAcknowledge.addEventListener("click", async () => {
  await setPrivacyAcknowledged(true);
  privacyCard.hidden = true;
  toggleButton.disabled = false;
  void maybeShowOnboarding();
});

const ONBOARDING_KEY = "onboardingDismissed";
async function maybeShowOnboarding(): Promise<void> {
  const { [ONBOARDING_KEY]: dismissed } = await chrome.storage.local.get(ONBOARDING_KEY);
  if (dismissed) return;
  const acknowledged = await getPrivacyAcknowledged();
  if (!acknowledged) return;
  onboardingCard.hidden = false;
}
onboardingDismiss.addEventListener("click", async () => {
  await chrome.storage.local.set({ [ONBOARDING_KEY]: true });
  onboardingCard.hidden = true;
});
void maybeShowOnboarding();

async function updateVideoHint(): Promise<void> {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    // Probe for <video> element via scripting — if none, show hint
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => document.querySelectorAll("video").length,
    });
    const hasVideo = results?.[0]?.result ? results[0].result > 0 : false;
    videoHint.style.display = hasVideo ? "none" : "block";
  } catch {
    videoHint.style.display = "none";
  }
}
void updateVideoHint();

overlayStyleSelect.addEventListener("change", () => {
  void setOverlayStyle(overlayStyleSelect.value as OverlayStyle);
});

if (devModeCheckbox) {
  devModeCheckbox.addEventListener("change", () => {
    void setDevMode(devModeCheckbox.checked);
  });
}

if (batterySaverCheckbox) {
  batterySaverCheckbox.addEventListener("change", () => {
    void setBatterySaver(batterySaverCheckbox.checked);
  });
}

if (confidenceInput) {
  confidenceInput.addEventListener("input", () => {
    updateConfidenceLabel();
    void setConfidenceThreshold(Number(confidenceInput.value) / 100);
  });
}

if (retentionSelect) {
  retentionSelect.addEventListener("change", () => {
    void setRetentionDays(Number(retentionSelect.value as RetentionDays));
  });
}

if (openSettings) {
  openSettings.addEventListener("click", (e) => {
    e.preventDefault();
    void chrome.tabs.create({ url: chrome.runtime.getURL("src/settings/index.html") });
  });
}

deleteHistory.addEventListener("click", async () => {
  if (!confirm("Delete all saved session history? This cannot be undone.")) return;
  await deleteAllSessions();
  statusEl.textContent = "History deleted";
});

historyLink.addEventListener("click", (event) => {
  event.preventDefault();
  void chrome.tabs.create({ url: chrome.runtime.getURL("src/history/index.html") });
});

void refreshStatus();
void getPrivacyAcknowledged().then((acknowledged) => {
  privacyCard.hidden = acknowledged;
  toggleButton.disabled = !acknowledged;
});
void getOverlayStyle().then((style) => {
  overlayStyleSelect.value = style;
});
void getDevMode().then((enabled) => {
  devModeCheckbox.checked = enabled;
});
void getBatterySaver().then((enabled) => {
  batterySaverCheckbox.checked = enabled;
});
void getConfidenceThreshold().then((value) => {
  confidenceInput.value = String(Math.round(value * 100));
  updateConfidenceLabel();
});
void getRetentionDays().then((value) => {
  retentionSelect.value = String(value);
});

chrome.runtime.onMessage.addListener((message: ExtensionMessage) => {
  if (message.type === "expression-results") {
    renderLive(message.faces);
  } else if (message.type === "stop-detection") {
    renderLive(undefined);
  }
  return false;
});
