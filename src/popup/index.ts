import type { ExtensionMessage } from "../lib/messaging";
import { getDevMode, getOverlayStyle, setDevMode, setOverlayStyle, type OverlayStyle } from "../lib/settings";

const toggleButton = document.getElementById("toggle") as HTMLButtonElement;
const statusEl = document.getElementById("status") as HTMLParagraphElement;
const overlayStyleSelect = document.getElementById("overlay-style") as HTMLSelectElement;
const devModeCheckbox = document.getElementById("dev-mode") as HTMLInputElement;
const historyLink = document.getElementById("history-link") as HTMLAnchorElement;

let timerHandle: ReturnType<typeof setInterval> | null = null;

function formatElapsed(startedAt: number): string {
  const totalSeconds = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

function render(running: boolean, sessionStartedAt?: number): void {
  toggleButton.textContent = running ? "Stop detection" : "Start detection";

  if (timerHandle !== null) {
    clearInterval(timerHandle);
    timerHandle = null;
  }

  if (running && sessionStartedAt !== undefined) {
    const update = () => {
      statusEl.textContent = `Detecting… ${formatElapsed(sessionStartedAt)}`;
    };
    update();
    timerHandle = setInterval(update, 1000);
  } else {
    statusEl.textContent = "Idle";
  }
}

async function refreshStatus(): Promise<void> {
  const response = (await chrome.runtime.sendMessage({ type: "get-status" } satisfies ExtensionMessage)) as
    | ExtensionMessage
    | undefined;
  if (response?.type === "detection-status") {
    render(response.running, response.sessionStartedAt);
  } else {
    render(false);
  }
}

toggleButton.addEventListener("click", async () => {
  toggleButton.disabled = true;
  const response = (await chrome.runtime.sendMessage({
    type: "toggle-detection",
  } satisfies ExtensionMessage)) as ExtensionMessage | undefined;
  toggleButton.disabled = false;
  if (response?.type === "detection-status") {
    render(response.running, response.sessionStartedAt);
  } else {
    render(false);
  }
});

overlayStyleSelect.addEventListener("change", () => {
  void setOverlayStyle(overlayStyleSelect.value as OverlayStyle);
});

devModeCheckbox.addEventListener("change", () => {
  void setDevMode(devModeCheckbox.checked);
});

historyLink.addEventListener("click", (event) => {
  event.preventDefault();
  void chrome.tabs.create({ url: chrome.runtime.getURL("src/history/index.html") });
});

void refreshStatus();
void getOverlayStyle().then((style) => {
  overlayStyleSelect.value = style;
});
void getDevMode().then((enabled) => {
  devModeCheckbox.checked = enabled;
});
