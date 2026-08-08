import type { ExtensionMessage } from "../lib/messaging";
import { appendSessionEvents, createSession, endSession, pruneSessions } from "../lib/session";
import { getBatterySaver, getConfidenceThreshold, getDevMode, getRetentionDays } from "../lib/settings";

// Serializes appendSessionEvents calls — each does its own storage read-modify-write,
// and two overlapping writes to the same session's key would lose one.
let eventWriteQueue: Promise<unknown> = Promise.resolve();

const OFFSCREEN_URL = "src/offscreen/index.html";
// An MV3 service worker can be evicted and restarted between events, which would
// silently drop a plain module-level variable. chrome.storage.session persists for
// the life of the browser session (cleared on browser close, not on SW eviction),
// so it's the correct place for "is detection running, and on which tab/session" state.
const ACTIVE_TAB_KEY = "activeTabId";
const ACTIVE_SESSION_ID_KEY = "activeSessionId";
const ACTIVE_SESSION_STARTED_AT_KEY = "activeSessionStartedAt";
const LAST_ERROR_KEY = "lastDetectionError";
const ACTIVE_BACKEND_KEY = "activeInferenceBackend";

async function getActiveTabId(): Promise<number | null> {
  const stored = await chrome.storage.session.get(ACTIVE_TAB_KEY);
  const value = stored[ACTIVE_TAB_KEY];
  return typeof value === "number" ? value : null;
}

async function getActiveSession(): Promise<{ id: string; startedAt: number } | null> {
  const stored = await chrome.storage.session.get([ACTIVE_SESSION_ID_KEY, ACTIVE_SESSION_STARTED_AT_KEY]);
  const id = stored[ACTIVE_SESSION_ID_KEY];
  const startedAt = stored[ACTIVE_SESSION_STARTED_AT_KEY];
  if (typeof id !== "string" || typeof startedAt !== "number") return null;
  return { id, startedAt };
}

async function setActiveState(
  state: { tabId: number; sessionId: string; sessionStartedAt: number; backend?: "webgpu" | "wasm" } | null,
): Promise<void> {
  if (state === null) {
    await chrome.storage.session.remove([ACTIVE_TAB_KEY, ACTIVE_SESSION_ID_KEY, ACTIVE_SESSION_STARTED_AT_KEY, ACTIVE_BACKEND_KEY]);
  } else {
    await chrome.storage.session.set({
      [ACTIVE_TAB_KEY]: state.tabId,
      [ACTIVE_SESSION_ID_KEY]: state.sessionId,
      [ACTIVE_SESSION_STARTED_AT_KEY]: state.sessionStartedAt,
      ...(state.backend ? { [ACTIVE_BACKEND_KEY]: state.backend } : {}),
    });
  }
}

async function setLastError(message: string | null): Promise<void> {
  if (message === null) await chrome.storage.session.remove(LAST_ERROR_KEY);
  else await chrome.storage.session.set({ [LAST_ERROR_KEY]: message });
}

async function ensureOffscreenDocument(): Promise<void> {
  const existing = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
  });
  if (existing.length > 0) return;

  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: [chrome.offscreen.Reason.USER_MEDIA],
    justification: "Runs on-device face detection/expression inference on a captured tab stream.",
  });
}

async function closeOffscreenDocument(): Promise<void> {
  const existing = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
  });
  if (existing.length > 0) await chrome.offscreen.closeDocument();
}

function getMediaStreamId(tabId: number): Promise<string> {
  return new Promise((resolve, reject) => {
    chrome.tabCapture.getMediaStreamId({ targetTabId: tabId }, (streamId) => {
      const error = chrome.runtime.lastError;
      if (error || !streamId) {
        reject(new Error(error?.message ?? "Chrome did not provide a capture stream."));
        return;
      }
      resolve(streamId);
    });
  });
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

async function ensureOptionalHostPermission(tab: chrome.tabs.Tab): Promise<void> {
  if (!tab.url) return;
  if (isAutoAllowedUrl(tab.url)) return;
  const pattern = toOriginPattern(tab.url);
  if (!pattern) return;
  const has = await chrome.permissions.contains({ origins: [pattern] });
  if (has) return;
  // Also covers case where user previously granted <all_urls>
  const hasAll = await chrome.permissions.contains({ origins: ["<all_urls>"] });
  if (hasAll) return;
  const granted = await chrome.permissions.request({ origins: [pattern] });
  if (!granted) {
    throw new Error("Permission denied for this site. Allow access to overlay expressions here.");
  }
  // Content scripts declared with optional_host_permissions are only injected on
  // next navigation. The current tab was already loaded before the grant, so the
  // overlay won't be reachable until it reloads.
  throw new Error("Permission granted — please reload this page and click Start again.");
}

async function ensureContentScript(tabId: number): Promise<void> {
  // After an extension reload, content scripts in open tabs are orphaned until reload.
  // Also after optional_host_permissions grant, the script isn't present until navigation.
  // Probe with a lightweight ping; if no listener, inject programmatically.
  try {
    await chrome.tabs.sendMessage(tabId, { type: "ping" });
    return;
  } catch {
    // No listener — try to inject. Resolve manifest's content_scripts js dynamically so hash changes don't break.
    const manifest = chrome.runtime.getManifest() as { content_scripts?: { js?: string[] }[] };
    const files = manifest.content_scripts?.[0]?.js;
    if (!files || files.length === 0) {
      throw new Error("Overlay not reachable — please reload this page and click Start again.");
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files });
    } catch {
      throw new Error("Overlay not reachable — please reload this page and click Start again.");
    }
    // Verify the injection succeeded — wait a tick for the listener to register.
    await new Promise((r) => setTimeout(r, 120));
    try {
      await chrome.tabs.sendMessage(tabId, { type: "ping" });
    } catch {
      throw new Error("Overlay not reachable — please reload this page and click Start again.");
    }
  }
}

async function startDetection(tabId: number): Promise<void> {
  let streamId: string;
  let captureSource: "tab" | "desktop" = "tab";
  try {
    streamId = await getMediaStreamId(tabId);
  } catch (error) {
    console.warn("[capture] tabCapture failed, trying desktopCapture fallback", error);
    streamId = await new Promise<string>((resolve, reject) => {
      try {
        chrome.desktopCapture.chooseDesktopMedia(["screen", "window"], (id) => {
          const lastErr = chrome.runtime.lastError;
          if (lastErr || !id) reject(new Error(lastErr?.message ?? "Desktop capture cancelled or unavailable."));
          else resolve(id);
        });
      } catch (e) {
        reject(e instanceof Error ? e : new Error(String(e)));
      }
    });
    captureSource = "desktop";
  }
  await ensureOffscreenDocument();
  // Ensure the content overlay is reachable before we start producing frames for it —
  // fixes "overlay doesn't appear when I switch to another tab after stopping in the first".
  // The previous tab's stop removed its canvas; the new tab may be orphaned after an extension reload.
  await ensureContentScript(tabId);

  const tab = await chrome.tabs.get(tabId);
  const session = await createSession(tab.title ?? tab.url ?? "Untitled tab");
  try {
    await setLastError(null);
    await setActiveState({ tabId, sessionId: session.id, sessionStartedAt: session.startedAt });
    const ready = (await chrome.runtime.sendMessage({
      type: "start-capture",
      tabId,
      streamId,
      sessionId: session.id,
      confidenceThreshold: await getConfidenceThreshold(),
      batterySaver: await getBatterySaver(),
      captureSource,
      devMode: await getDevMode(),
    } satisfies ExtensionMessage)) as ExtensionMessage | undefined;
    if (ready?.type !== "capture-ready") {
      throw new Error("The on-device detector did not finish initializing.");
    }
    await setActiveState({ tabId, sessionId: session.id, sessionStartedAt: session.startedAt, backend: ready.backend });
    await chrome.action.setBadgeText({ text: "ON" });
  } catch (error) {
    await endSession(session.id);
    await setActiveState(null);
    await closeOffscreenDocument();
    throw error;
  }
}

async function stopDetection(): Promise<void> {
  const activeTabId = await getActiveTabId();
  const session = await getActiveSession();
  try {
    await chrome.runtime.sendMessage({ type: "stop-detection" } satisfies ExtensionMessage);
    if (activeTabId !== null) await chrome.tabs.sendMessage(activeTabId, { type: "stop-detection" } satisfies ExtensionMessage).catch(() => {});
  } catch (error) {
    console.warn("[capture] stop message failed; continuing cleanup", error);
  } finally {
    await closeOffscreenDocument();
    if (session) await endSession(session.id);
    await setActiveState(null);
    await chrome.action.setBadgeText({ text: "" });
  }
}

// If the tab being captured is closed or navigates away mid-detection, tabCapture
// tears itself down but our persisted state wouldn't otherwise know to follow.
chrome.tabs.onRemoved.addListener((tabId) => {
  void (async () => {
    if ((await getActiveTabId()) === tabId) await stopDetection();
  })();
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  void (async () => {
    if (changeInfo.url !== undefined || changeInfo.status === "loading") {
      if ((await getActiveTabId()) === tabId) {
        await setLastError("Tab navigated — detection stopped. Start again on the new page.");
        await stopDetection();
      }
    }
  })();
});

// Forward Dev mode toggle to offscreen (offscreen can't read chrome.storage)
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "sync" && changes.devMode) {
    const enabled = changes.devMode.newValue === true;
    void chrome.runtime.sendMessage({ type: "dev-mode-update", enabled } satisfies ExtensionMessage).catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  if (message.type === "expression-results") {
    void (async () => {
      const activeTabId = await getActiveTabId();
      if (activeTabId === null) return;
      try {
        await chrome.tabs.sendMessage(activeTabId, message);
      } catch {
        // Content script orphaned (extension reload) — lazily re-inject and retry once; swallow only if tab closed.
        try {
          const manifest = chrome.runtime.getManifest() as { content_scripts?: { js?: string[] }[] };
          const files = manifest.content_scripts?.[0]?.js;
          if (files?.length) await chrome.scripting.executeScript({ target: { tabId: activeTabId }, files });
          await new Promise((r) => setTimeout(r, 80));
          await chrome.tabs.sendMessage(activeTabId, message);
        } catch {
          // Tab may have navigated/closed mid-delivery; queue an error for popup so user sees why overlay is blank.
          await setLastError("Overlay not reachable — reload the tab and click Start again.").catch(() => {});
        }
      }
      chrome.runtime.sendMessage(message).catch(() => {});
    })();
    return false;
  }

  if (message.type === "debug-classifier-image") {
    void (async () => {
      const activeTabId = await getActiveTabId();
      if (activeTabId === null) return;
      try {
        await chrome.tabs.sendMessage(activeTabId, message);
      } catch {
        try {
          const manifest = chrome.runtime.getManifest() as { content_scripts?: { js?: string[] }[] };
          const files = manifest.content_scripts?.[0]?.js;
          if (files?.length) await chrome.scripting.executeScript({ target: { tabId: activeTabId }, files });
          await new Promise((r) => setTimeout(r, 80));
          await chrome.tabs.sendMessage(activeTabId, message);
        } catch {}
      }
    })();
    return false;
  }

  if (message.type === "session-events") {
    const { sessionId, events } = message;
    eventWriteQueue = eventWriteQueue
      .then(() => appendSessionEvents(sessionId, events))
      .catch((err: unknown) => console.error("[session] appendSessionEvents failed", sessionId, err));
    return false;
  }

  if (message.type === "detection-error") {
    void (async () => {
      await setLastError(message.message);
      if (await getActiveTabId() !== null) await stopDetection();
    })();
    return false;
  }

  if (message.type === "get-status") {
    void (async () => {
      const session = await getActiveSession();
      const storedError = await chrome.storage.session.get(LAST_ERROR_KEY);
      const storedBackend = await chrome.storage.session.get(ACTIVE_BACKEND_KEY);
      const error = typeof storedError[LAST_ERROR_KEY] === "string" ? storedError[LAST_ERROR_KEY] : undefined;
      if (error) await setLastError(null);
      sendResponse({
        type: "detection-status",
        running: session !== null,
        sessionStartedAt: session?.startedAt,
        error,
        backend: storedBackend[ACTIVE_BACKEND_KEY] === "webgpu" || storedBackend[ACTIVE_BACKEND_KEY] === "wasm" ? storedBackend[ACTIVE_BACKEND_KEY] : undefined,
      } satisfies ExtensionMessage);
    })();
    return true; // keep the message channel open for the async sendResponse above
  }

  if (message.type === "toggle-detection") {
    void (async () => {
      try {
        const activeTabId = await getActiveTabId();
        if (activeTabId !== null) {
          await stopDetection();
          sendResponse({ type: "detection-status", running: false } satisfies ExtensionMessage);
          return;
        }
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (tab?.id === undefined) {
          sendResponse({ type: "detection-error", message: "No active tab is available for capture.", recoverable: true } satisfies ExtensionMessage);
          return;
        }
        await ensureOptionalHostPermission(tab);
        await pruneSessions(await getRetentionDays());
        await startDetection(tab.id);
        const session = await getActiveSession();
        const backendState = await chrome.storage.session.get(ACTIVE_BACKEND_KEY);
        sendResponse({
          type: "detection-status",
          running: true,
          sessionStartedAt: session?.startedAt,
          backend: backendState[ACTIVE_BACKEND_KEY] === "webgpu" || backendState[ACTIVE_BACKEND_KEY] === "wasm" ? backendState[ACTIVE_BACKEND_KEY] : undefined,
        } satisfies ExtensionMessage);
      } catch (error) {
        const message = error instanceof Error ? error.message : "Capture could not be started.";
        console.error("[capture] start/stop failed", error);
        sendResponse({ type: "detection-error", message, recoverable: true } satisfies ExtensionMessage);
      }
    })();
    return true; // keep the message channel open for the async sendResponse above
  }

  return false;
});
