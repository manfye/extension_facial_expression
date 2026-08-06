import type { ExtensionMessage } from "../lib/messaging";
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
const devModeCheckbox = document.getElementById("dev-mode") as HTMLInputElement;
const batterySaverCheckbox = document.getElementById("battery-saver") as HTMLInputElement;
const historyLink = document.getElementById("history-link") as HTMLAnchorElement;
const privacyCard = document.getElementById("privacy-card") as HTMLElement;
const privacyAcknowledge = document.getElementById("privacy-acknowledge") as HTMLButtonElement;
const confidenceInput = document.getElementById("confidence-threshold") as HTMLInputElement;
const confidenceValue = document.getElementById("confidence-value") as HTMLSpanElement;
const retentionSelect = document.getElementById("retention-days") as HTMLSelectElement;
const deleteHistory = document.getElementById("delete-history") as HTMLButtonElement;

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

function render(running: boolean, sessionStartedAt?: number, error?: string, backend?: "webgpu" | "wasm"): void {
  toggleButton.textContent = running ? "Stop detection" : "Start detection";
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

toggleButton.addEventListener("click", async () => {
  toggleButton.disabled = true;
  if (!toggleButton.classList.contains("running")) statusEl.textContent = "Starting on-device models…";
  try {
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
});

overlayStyleSelect.addEventListener("change", () => {
  void setOverlayStyle(overlayStyleSelect.value as OverlayStyle);
});

devModeCheckbox.addEventListener("change", () => {
  void setDevMode(devModeCheckbox.checked);
});

batterySaverCheckbox.addEventListener("change", () => {
  void setBatterySaver(batterySaverCheckbox.checked);
});

confidenceInput.addEventListener("input", () => {
  updateConfidenceLabel();
  void setConfidenceThreshold(Number(confidenceInput.value) / 100);
});

retentionSelect.addEventListener("change", () => {
  void setRetentionDays(Number(retentionSelect.value) as RetentionDays);
});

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
