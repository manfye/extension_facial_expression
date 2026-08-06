import type { ExtensionMessage } from "../lib/messaging";
import { createSession, endSession } from "../lib/session";

const OFFSCREEN_URL = "src/offscreen/index.html";
// An MV3 service worker can be evicted and restarted between events, which would
// silently drop a plain module-level variable. chrome.storage.session persists for
// the life of the browser session (cleared on browser close, not on SW eviction),
// so it's the correct place for "is detection running, and on which tab/session" state.
const ACTIVE_TAB_KEY = "activeTabId";
const ACTIVE_SESSION_ID_KEY = "activeSessionId";
const ACTIVE_SESSION_STARTED_AT_KEY = "activeSessionStartedAt";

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

async function setActiveState(state: { tabId: number; sessionId: string; sessionStartedAt: number } | null): Promise<void> {
  if (state === null) {
    await chrome.storage.session.remove([ACTIVE_TAB_KEY, ACTIVE_SESSION_ID_KEY, ACTIVE_SESSION_STARTED_AT_KEY]);
  } else {
    await chrome.storage.session.set({
      [ACTIVE_TAB_KEY]: state.tabId,
      [ACTIVE_SESSION_ID_KEY]: state.sessionId,
      [ACTIVE_SESSION_STARTED_AT_KEY]: state.sessionStartedAt,
    });
  }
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
  return new Promise((resolve) => {
    chrome.tabCapture.getMediaStreamId({ targetTabId: tabId }, resolve);
  });
}

async function startDetection(tabId: number): Promise<void> {
  const streamId = await getMediaStreamId(tabId);
  await ensureOffscreenDocument();

  const tab = await chrome.tabs.get(tabId);
  const session = await createSession(tab.title ?? tab.url ?? "Untitled tab");
  await setActiveState({ tabId, sessionId: session.id, sessionStartedAt: session.startedAt });

  await chrome.runtime.sendMessage({
    type: "start-capture",
    tabId,
    streamId,
    sessionId: session.id,
  } satisfies ExtensionMessage);
  await chrome.action.setBadgeText({ text: "ON" });
}

async function stopDetection(): Promise<void> {
  const session = await getActiveSession();
  await chrome.runtime.sendMessage({ type: "stop-detection" } satisfies ExtensionMessage);
  await closeOffscreenDocument();
  if (session) await endSession(session.id);
  await setActiveState(null);
  await chrome.action.setBadgeText({ text: "" });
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

  if (message.type === "get-status") {
    void (async () => {
      const session = await getActiveSession();
      sendResponse({
        type: "detection-status",
        running: session !== null,
        sessionStartedAt: session?.startedAt,
      } satisfies ExtensionMessage);
    })();
    return true; // keep the message channel open for the async sendResponse above
  }

  if (message.type === "toggle-detection") {
    void (async () => {
      const activeTabId = await getActiveTabId();
      if (activeTabId !== null) {
        await stopDetection();
        sendResponse({ type: "detection-status", running: false } satisfies ExtensionMessage);
        return;
      }
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab?.id === undefined) {
        sendResponse({ type: "detection-status", running: false } satisfies ExtensionMessage);
        return;
      }
      await startDetection(tab.id);
      const session = await getActiveSession();
      sendResponse({
        type: "detection-status",
        running: true,
        sessionStartedAt: session?.startedAt,
      } satisfies ExtensionMessage);
    })();
    return true; // keep the message channel open for the async sendResponse above
  }

  return false;
});
