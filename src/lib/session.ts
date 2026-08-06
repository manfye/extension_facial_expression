// Per-session recording of expression changes, stored in chrome.storage.local so it
// survives across popup/background lifecycle and is browsable later from the history
// page. Only *changes* are recorded (see offscreen/index.ts), not a raw per-tick
// time series — a continuous 200ms-interval log would grow unboundedly for no benefit.

export interface SessionSummary {
  id: string;
  startedAt: number;
  endedAt: number | null;
  tabTitle: string;
}

export interface SessionEvent {
  timestamp: number;
  /**
   * FaceTracker's track id, reused here as an approximate "speaker id" — stable while
   * a face stays continuously visible, but a new id is assigned if it leaves frame and
   * returns. Not true face recognition/re-identification.
   */
  speakerId: number;
  label: string;
  confidence: number;
}

const SESSIONS_KEY = "sessions";
const eventsKey = (sessionId: string): string => `sessionEvents:${sessionId}`;

export async function createSession(tabTitle: string): Promise<SessionSummary> {
  const session: SessionSummary = {
    id: `session-${Date.now()}-${crypto.randomUUID()}`,
    startedAt: Date.now(),
    endedAt: null,
    tabTitle,
  };
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  const existing = (sessions as SessionSummary[] | undefined) ?? [];
  await chrome.storage.local.set({ [SESSIONS_KEY]: [session, ...existing] });
  return session;
}

export async function pruneSessions(retentionDays: number): Promise<void> {
  if (retentionDays <= 0) return;
  const cutoff = Date.now() - retentionDays * 24 * 60 * 60 * 1000;
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  const existing = (sessions as SessionSummary[] | undefined) ?? [];
  const expired = existing.filter((session) => session.endedAt !== null && session.endedAt < cutoff);
  if (expired.length === 0) return;
  await chrome.storage.local.set({ [SESSIONS_KEY]: existing.filter((session) => !expired.includes(session)) });
  await chrome.storage.local.remove(expired.map((session) => eventsKey(session.id)));
}

export async function deleteAllSessions(): Promise<void> {
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  const existing = (sessions as SessionSummary[] | undefined) ?? [];
  await chrome.storage.local.remove([SESSIONS_KEY, ...existing.map((session) => eventsKey(session.id))]);
}

export async function endSession(sessionId: string): Promise<void> {
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  const existing = (sessions as SessionSummary[] | undefined) ?? [];
  const updated = existing.map((s) => (s.id === sessionId ? { ...s, endedAt: Date.now() } : s));
  await chrome.storage.local.set({ [SESSIONS_KEY]: updated });
}

export async function listSessions(): Promise<SessionSummary[]> {
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  return (sessions as SessionSummary[] | undefined) ?? [];
}

export async function deleteSession(sessionId: string): Promise<void> {
  const { [SESSIONS_KEY]: sessions } = await chrome.storage.local.get(SESSIONS_KEY);
  const existing = (sessions as SessionSummary[] | undefined) ?? [];
  await chrome.storage.local.set({ [SESSIONS_KEY]: existing.filter((s) => s.id !== sessionId) });
  await chrome.storage.local.remove(eventsKey(sessionId));
}

export async function getSessionEvents(sessionId: string): Promise<SessionEvent[]> {
  const key = eventsKey(sessionId);
  const stored = await chrome.storage.local.get(key);
  return (stored[key] as SessionEvent[] | undefined) ?? [];
}

/**
 * Appends multiple events in one read-modify-write. Callers must batch same-tick
 * events into a single call rather than calling this once per event — concurrent
 * get+set pairs on the same key would silently drop events to a lost update.
 */
export async function appendSessionEvents(sessionId: string, events: SessionEvent[]): Promise<void> {
  if (events.length === 0) return;
  const key = eventsKey(sessionId);
  const stored = await chrome.storage.local.get(key);
  const existing = (stored[key] as SessionEvent[] | undefined) ?? [];
  await chrome.storage.local.set({ [key]: [...existing, ...events] });
}
