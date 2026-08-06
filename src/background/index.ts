import type { ExtensionMessage } from "../lib/messaging";
import { appendSessionEvents, createSession, endSession, pruneSessions } from "../lib/session";
import { getBatterySaver, getConfidenceThreshold, getRetentionDays } from "../lib/settings";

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

async function startDetection(tabId: number): Promise<void> {
  const streamId = await getMediaStreamId(tabId);
  await ensureOffscreenDocument();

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

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  if (message.type === "expression-results") {
    void (async () => {
      const activeTabId = await getActiveTabId();
      if (activeTabId === null) return;
      // Relay inference results from the offscreen document to the content script
      // running in the captured tab, which owns the on-page overlay. This rejects
      // with "Receiving end does not exist" whenever the tab has no content script
      // yet (e.g. it was open before the extension was last reloaded) — harmless
      // and expected, so swallow it rather than leaving an uncaught rejection.
      chrome.tabs.sendMessage(activeTabId, message).catch(() => {});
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
