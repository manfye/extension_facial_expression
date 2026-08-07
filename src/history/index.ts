import { colorForId } from "../lib/color";
import { emojiForExpression } from "../lib/emoji";
import { deleteSession, getSessionEvents, listSessions, type SessionEvent, type SessionSummary } from "../lib/session";

const container = document.getElementById("sessions") as HTMLDivElement;
const countEl = document.getElementById("session-count") as HTMLSpanElement;
const exportJsonBtn = document.getElementById("export-json") as HTMLButtonElement;
const exportCsvBtn = document.getElementById("export-csv") as HTMLButtonElement;

function downloadText(filename: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvEscape(value: string): string {
  if (value.includes('"') || value.includes(",") || value.includes("\n")) return `"${value.replace(/"/g, '""')}"`;
  return value;
}

function sessionEventsToCsv(session: SessionSummary, events: SessionEvent[]): string {
  const header = ["sessionId", "tabTitle", "sessionStartedAt", "sessionEndedAt", "eventTimestamp", "offsetSeconds", "speakerId", "label", "confidence"].join(",");
  const rows = events.map((e) => {
    const offset = Math.round((e.timestamp - session.startedAt) / 1000);
    return [
      csvEscape(session.id),
      csvEscape(session.tabTitle),
      String(session.startedAt),
      String(session.endedAt ?? ""),
      String(e.timestamp),
      String(offset),
      String(e.speakerId),
      csvEscape(e.label),
      String(e.confidence),
    ].join(",");
  });
  return [header, ...rows].join("\n");
}

function formatDuration(startedAt: number, endedAt: number | null): string {
  const ms = (endedAt ?? Date.now()) - startedAt;
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}m ${seconds}s`;
}

// session.tabTitle comes from an arbitrary web page's document.title, which is
// untrusted content — build every node with createElement/textContent below rather
// than interpolating strings into innerHTML, so a hostile page title can't inject markup.

function buildSummaryChips(events: SessionEvent[]): HTMLElement | null {
  if (events.length === 0) return null;

  // Latest event per speaker = their current/last-seen expression for this session.
  const latestBySpeaker = new Map<number, SessionEvent>();
  for (const event of events) {
    latestBySpeaker.set(event.speakerId, event);
  }

  const wrap = document.createElement("div");
  wrap.className = "session-summary";
  const speakerIds = [...latestBySpeaker.keys()].sort((a, b) => a - b);
  for (const speakerId of speakerIds) {
    const event = latestBySpeaker.get(speakerId)!;
    const chip = document.createElement("span");
    chip.className = "summary-chip";
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = colorForId(speakerId);
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(`${emojiForExpression(event.label)} #${speakerId} ${event.label}`));
    wrap.appendChild(chip);
  }
  return wrap;
}

const chartStyleSelect = document.getElementById("chart-style") as HTMLSelectElement;
type ChartStyle = "river" | "stepped" | "heat";
let currentChartStyle: ChartStyle = "river";
const CHART_STYLE_KEY = "historyChartStyle";
void chrome.storage.sync.get(CHART_STYLE_KEY).then((v) => {
  const s = (v as Record<string, unknown>)[CHART_STYLE_KEY];
  if (s === "river" || s === "stepped" || s === "heat") {
    currentChartStyle = s;
    chartStyleSelect.value = s;
  }
});
chartStyleSelect.addEventListener("change", () => {
  const v = chartStyleSelect.value as ChartStyle;
  if (v === "river" || v === "stepped" || v === "heat") {
    currentChartStyle = v;
    void chrome.storage.sync.set({ [CHART_STYLE_KEY]: v });
    // re-render open charts
    document.querySelectorAll<HTMLElement>(".chart-wrap").forEach((el) => {
      const sessionId = el.getAttribute("data-session-id");
      const startedAt = Number(el.getAttribute("data-started-at"));
      if (!sessionId || !startedAt) return;
      const cached = (window as unknown as { __historyCache?: Map<string, { events: SessionEvent[]; session: SessionSummary }> }).__historyCache?.get(sessionId);
      if (!cached) return;
      const newChart = buildChart(cached.events, cached.session.startedAt, cached.session);
      if (newChart) {
        newChart.setAttribute("data-session-id", sessionId);
        newChart.setAttribute("data-started-at", String(startedAt));
        el.replaceWith(newChart);
      }
    });
  }
});

const SVG_NS = "http://www.w3.org/2000/svg";
const CHART_LABELS = ["angry", "disgust", "fearful", "surprised", "sad", "neutral", "happy", "uncertain"];
const EMOTION_COLOR: Record<string, string> = {
  angry: "#ff4d6d",
  disgust: "#7ac47a",
  fearful: "#88c0ff",
  surprised: "#ffb86c",
  sad: "#5ab0ff",
  neutral: "#d0d0d0",
  happy: "#ffdd33",
  uncertain: "#9a9aa6",
};

function buildChart(events: SessionEvent[], sessionStartedAt: number, session?: SessionSummary): HTMLElement | null {
  if (currentChartStyle === "river") return buildRiverChart(events, sessionStartedAt, session);
  if (currentChartStyle === "heat") return buildHeatChart(events, sessionStartedAt);
  return buildSteppedChart(events, sessionStartedAt);
}

function buildSteppedChart(events: SessionEvent[], sessionStartedAt: number): HTMLElement | null {
  if (events.length === 0) return null;

  const width = 640;
  const height = 40 + CHART_LABELS.length * 24;
  const leftPad = 64;
  const rightPad = 12;
  const topPad = 10;
  const plotWidth = width - leftPad - rightPad;

  const maxOffsetSeconds = Math.max(
    1,
    Math.max(...events.map((event) => (event.timestamp - sessionStartedAt) / 1000)),
  );

  const yForLabel = (label: string): number => {
    const index = CHART_LABELS.includes(label) ? CHART_LABELS.indexOf(label) : CHART_LABELS.length - 1;
    return topPad + index * 24 + 12;
  };
  const xForTimestamp = (timestamp: number): number => {
    const offsetSeconds = (timestamp - sessionStartedAt) / 1000;
    return leftPad + (offsetSeconds / maxOffsetSeconds) * plotWidth;
  };

  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.classList.add("expression-chart");

  // Row gridlines + axis labels, one per expression.
  CHART_LABELS.forEach((label, index) => {
    const y = topPad + index * 24 + 12;
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", String(leftPad));
    line.setAttribute("x2", String(width - rightPad));
    line.setAttribute("y1", String(y));
    line.setAttribute("y2", String(y));
    line.setAttribute("class", "chart-gridline");
    svg.appendChild(line);

    const text = document.createElementNS(SVG_NS, "text");
    text.setAttribute("x", String(leftPad - 8));
    text.setAttribute("y", String(y));
    text.setAttribute("class", "chart-axis-label");
    text.textContent = label;
    svg.appendChild(text);
  });

  // One polyline + point set per speaker, in a stable color matching the rest of the UI.
  const bySpeaker = new Map<number, SessionEvent[]>();
  for (const event of events) {
    const list = bySpeaker.get(event.speakerId) ?? [];
    list.push(event);
    bySpeaker.set(event.speakerId, list);
  }

  for (const [speakerId, speakerEvents] of bySpeaker) {
    const color = colorForId(speakerId);
    const points = speakerEvents
      .map((event) => `${xForTimestamp(event.timestamp)},${yForLabel(event.label)}`)
      .join(" ");

    const polyline = document.createElementNS(SVG_NS, "polyline");
    polyline.setAttribute("points", points);
    polyline.setAttribute("class", "chart-line");
    polyline.style.stroke = color;
    svg.appendChild(polyline);

    for (const event of speakerEvents) {
      const circle = document.createElementNS(SVG_NS, "circle");
      circle.setAttribute("cx", String(xForTimestamp(event.timestamp)));
      circle.setAttribute("cy", String(yForLabel(event.label)));
      circle.setAttribute("r", "3.5");
      circle.setAttribute("class", "chart-point");
      circle.style.fill = color;
      const title = document.createElementNS(SVG_NS, "title");
      title.textContent = `#${speakerId} ${event.label} at +${Math.round((event.timestamp - sessionStartedAt) / 1000)}s`;
      circle.appendChild(title);
      svg.appendChild(circle);
    }
  }

  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  wrap.appendChild(svg);
  return wrap;
}

function buildRiverChart(events: SessionEvent[], sessionStartedAt: number, session?: SessionSummary): HTMLElement | null {
  if (events.length === 0) return null;
  const totalMs = Math.max(1, (session?.endedAt ?? events[events.length - 1]!.timestamp) - sessionStartedAt);
  const bySpeaker = new Map<number, SessionEvent[]>();
  for (const e of events) {
    const l = bySpeaker.get(e.speakerId) ?? [];
    l.push(e);
    bySpeaker.set(e.speakerId, l);
  }
  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  // donut summary
  const counts = new Map<string, number>();
  for (const e of events) counts.set(e.label, (counts.get(e.label) ?? 0) + 1);
  const total = events.length;
  const donut = document.createElement("div");
  donut.style.cssText = "display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px; font-size:11px; color:var(--text-muted);";
  for (const [label, c] of [...counts.entries()].sort((a, b) => b[1] - a[1])) {
    const chip = document.createElement("span");
    chip.style.cssText = `display:inline-flex; align-items:center; gap:4px; padding:2px 7px; border-radius:20px; background:var(--surface-raised); border:1px solid var(--border);`;
    const dot = document.createElement("span");
    dot.style.cssText = `width:7px; height:7px; border-radius:50%; background:${EMOTION_COLOR[label] ?? "#888"};`;
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(`${label} ${Math.round((c / total) * 100)}%`));
    donut.appendChild(chip);
  }
  wrap.appendChild(donut);
  // per speaker river
  for (const [speakerId, list] of [...bySpeaker.entries()].sort((a, b) => a[0] - b[0])) {
    const row = document.createElement("div");
    row.style.cssText = "display:flex; align-items:center; gap:8px; margin-bottom:6px;";
    const lab = document.createElement("span");
    lab.style.cssText = `font-size:11px; color:var(--text-muted); min-width:42px; display:flex; align-items:center; gap:4px;`;
    const dot = document.createElement("span");
    dot.style.cssText = `width:7px; height:7px; border-radius:50%; background:${colorForId(speakerId)};`;
    lab.appendChild(dot);
    lab.appendChild(document.createTextNode(`#${speakerId}`));
    row.appendChild(lab);
    const bar = document.createElement("div");
    bar.style.cssText = "flex:1; height:22px; display:flex; border-radius:6px; overflow:hidden; border:1px solid var(--border); background:var(--surface-raised);";
    const sorted = [...list].sort((a, b) => a.timestamp - b.timestamp);
    for (let i = 0; i < sorted.length; i++) {
      const cur = sorted[i]!;
      const nxt = sorted[i + 1];
      const segMs = (nxt ? nxt.timestamp : (session?.endedAt ?? cur.timestamp + 1000)) - cur.timestamp;
      const w = Math.max(2, (segMs / totalMs) * 100);
      const seg = document.createElement("div");
      seg.style.cssText = `width:${w}%; background:${EMOTION_COLOR[cur.label] ?? "#888"}; display:flex; align-items:center; justify-content:center; font-size:10px;`;
      seg.title = `${cur.label} ${Math.round(cur.confidence * 100)}% @ +${Math.round((cur.timestamp - sessionStartedAt) / 1000)}s`;
      seg.textContent = cur.label.length > 7 ? emojiForExpression(cur.label) : "";
      bar.appendChild(seg);
    }
    row.appendChild(bar);
    wrap.appendChild(row);
  }
  return wrap;
}

function buildHeatChart(events: SessionEvent[], sessionStartedAt: number): HTMLElement | null {
  if (events.length === 0) return null;
  const bySpeaker = new Map<number, SessionEvent[]>();
  for (const e of events) bySpeaker.set(e.speakerId, [...(bySpeaker.get(e.speakerId) ?? []), e]);
  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  // insights
  const counts = new Map<string, number>();
  for (const e of events) counts.set(e.label, (counts.get(e.label) ?? 0) + 1);
  const dominant = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
  const switches = events.length;
  const insights = document.createElement("div");
  insights.style.cssText = "display:flex; gap:8px; flex-wrap:wrap; margin-bottom:8px; font-size:11px; color:var(--text-muted);";
  if (dominant) {
    const c = document.createElement("span");
    c.style.cssText = "padding:3px 8px; border-radius:20px; background:var(--surface-raised); border:1px solid var(--border);";
    c.textContent = `Dominant: ${dominant[0]} ${Math.round((dominant[1] / events.length) * 100)}%`;
    insights.appendChild(c);
  }
  const sw = document.createElement("span");
  sw.style.cssText = "padding:3px 8px; border-radius:20px; background:var(--surface-raised); border:1px solid var(--border);";
  sw.textContent = `${switches} switches`;
  insights.appendChild(sw);
  wrap.appendChild(insights);
  // heat rows
  for (const [speakerId, list] of [...bySpeaker.entries()].sort((a, b) => a[0] - b[0])) {
    const row = document.createElement("div");
    row.style.cssText = "display:flex; align-items:center; gap:8px; margin-bottom:6px;";
    const lab = document.createElement("span");
    lab.style.cssText = `font-size:11px; color:var(--text-muted); min-width:42px; display:flex; align-items:center; gap:4px;`;
    const dot = document.createElement("span");
    dot.style.cssText = `width:7px; height:7px; border-radius:50%; background:${colorForId(speakerId)};`;
    lab.appendChild(dot);
    lab.appendChild(document.createTextNode(`#${speakerId}`));
    row.appendChild(lab);
    const strip = document.createElement("div");
    strip.style.cssText = "flex:1; height:18px; display:flex; border-radius:4px; overflow:hidden; border:1px solid var(--border);";
    const sorted = [...list].sort((a, b) => a.timestamp - b.timestamp);
    for (const e of sorted) {
      const seg = document.createElement("div");
      const w = `${100 / Math.max(1, sorted.length)}%`;
      seg.style.cssText = `width:${w}; background:${EMOTION_COLOR[e.label] ?? "#888"}; opacity:${0.45 + e.confidence * 0.55};`;
      seg.title = `${e.label} ${Math.round(e.confidence * 100)}% @ +${Math.round((e.timestamp - sessionStartedAt) / 1000)}s`;
      strip.appendChild(seg);
    }
    row.appendChild(strip);
    wrap.appendChild(row);
  }
  // keep original stepped svg as mini overview underneath
  const mini = buildSteppedChart(events, sessionStartedAt);
  if (mini) {
    mini.style.opacity = "0.55";
    mini.style.marginTop = "8px";
    wrap.appendChild(mini);
  }
  return wrap;
}

function buildTimeline(events: SessionEvent[], sessionStartedAt: number): HTMLElement {
  if (events.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-sub";
    empty.textContent = "No expression changes recorded.";
    return empty;
  }

  const list = document.createElement("ul");
  list.className = "timeline";
  for (const event of events) {
    const offsetSeconds = Math.max(0, Math.round((event.timestamp - sessionStartedAt) / 1000));
    const item = document.createElement("li");

    const emoji = document.createElement("span");
    emoji.className = "emoji";
    emoji.textContent = emojiForExpression(event.label);
    item.appendChild(emoji);

    const label = document.createElement("span");
    label.className = "t-label";
    label.textContent = event.label;
    item.appendChild(label);

    const speaker = document.createElement("span");
    speaker.className = "t-speaker";
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = colorForId(event.speakerId);
    speaker.appendChild(dot);
    speaker.appendChild(document.createTextNode(`#${event.speakerId}`));
    item.appendChild(speaker);

    const time = document.createElement("span");
    time.className = "t-time";
    time.textContent = `+${offsetSeconds}s`;
    item.appendChild(time);

    const confidence = document.createElement("span");
    confidence.className = "t-confidence";
    confidence.textContent = `${Math.round(event.confidence * 100)}%`;
    item.appendChild(confidence);

    list.appendChild(item);
  }
  return list;
}

function renderSession(session: SessionSummary, onDeleted: () => void): HTMLElement {
  const wrapper = document.createElement("div");
  wrapper.className = "session";

  const header = document.createElement("div");
  header.className = "session-header";

  const toggle = document.createElement("button");
  toggle.className = "session-toggle";
  toggle.type = "button";
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-label", `Show events for ${session.tabTitle || "Untitled tab"}`);

  const chevron = document.createElement("span");
  chevron.className = "chevron";
  chevron.textContent = "▶";
  toggle.appendChild(chevron);

  const main = document.createElement("div");
  main.className = "session-main";

  const titleRow = document.createElement("div");
  titleRow.className = "session-title-row";
  const title = document.createElement("span");
  title.className = "session-title";
  title.textContent = session.tabTitle || "Untitled tab";
  titleRow.appendChild(title);
  if (session.endedAt === null) {
    const badge = document.createElement("span");
    badge.className = "live-badge";
    badge.textContent = "Live";
    titleRow.appendChild(badge);
  }
  main.appendChild(titleRow);

  const meta = document.createElement("div");
  meta.className = "session-meta";
  meta.textContent = `${new Date(session.startedAt).toLocaleString()} · ${formatDuration(session.startedAt, session.endedAt)}`;
  main.appendChild(meta);

  toggle.appendChild(main);
  header.appendChild(toggle);

  const actions = document.createElement("div");
  actions.className = "header-actions";
  const exportBtn = document.createElement("button");
  exportBtn.className = "icon-btn";
  exportBtn.title = "Export session CSV";
  exportBtn.setAttribute("aria-label", `Export session ${session.tabTitle || "Untitled tab"} as CSV`);
  exportBtn.textContent = "⤓";
  exportBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    void getSessionEvents(session.id).then((events) => {
      const csv = sessionEventsToCsv(session, events);
      downloadText(`${session.id}.csv`, csv, "text/csv");
    });
  });
  actions.appendChild(exportBtn);
  const deleteBtn = document.createElement("button");
  deleteBtn.className = "icon-btn";
  deleteBtn.title = "Delete session";
  deleteBtn.setAttribute("aria-label", `Delete session ${session.tabTitle || "Untitled tab"}`);
  deleteBtn.textContent = "✕";
  deleteBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    if (!confirm(`Delete session "${session.tabTitle || "Untitled tab"}"? This can't be undone.`)) return;
    void deleteSession(session.id).then(onDeleted);
  });
  actions.appendChild(deleteBtn);
  header.appendChild(actions);

  wrapper.appendChild(header);

  const eventsContainer = document.createElement("div");
  eventsContainer.className = "events";
  wrapper.appendChild(eventsContainer);

  // cache for chart style switching without re-fetch
  const globalCache = ((window as unknown as { __historyCache?: Map<string, { events: SessionEvent[]; session: SessionSummary }> }).__historyCache ??= new Map());
  let loaded = false;
  toggle.addEventListener("click", () => {
    const isOpen = eventsContainer.classList.toggle("open");
    chevron.classList.toggle("open", isOpen);
    toggle.setAttribute("aria-expanded", String(isOpen));
    if (isOpen && !loaded) {
      loaded = true;
      void getSessionEvents(session.id).then((events) => {
        globalCache.set(session.id, { events, session });
        const summary = buildSummaryChips(events);
        if (summary) eventsContainer.appendChild(summary);
        const chart = buildChart(events, session.startedAt, session);
        if (chart) {
          chart.setAttribute("data-session-id", session.id);
          chart.setAttribute("data-started-at", String(session.startedAt));
          eventsContainer.appendChild(chart);
        }
        eventsContainer.appendChild(buildTimeline(events, session.startedAt));
      });
    }
  });

  return wrapper;
}

async function render(): Promise<void> {
  container.replaceChildren();
  const sessions = await listSessions();
  const hasSessions = sessions.length > 0;
  exportJsonBtn.disabled = !hasSessions;
  exportCsvBtn.disabled = !hasSessions;

  if (sessions.length === 0) {
    countEl.textContent = "";
    const empty = document.createElement("div");
    empty.className = "empty";
    const icon = document.createElement("div");
    icon.className = "empty-icon";
    icon.textContent = "📭";
    empty.appendChild(icon);
    const text = document.createElement("p");
    text.textContent = "No sessions recorded yet.";
    text.style.margin = "0";
    empty.appendChild(text);
    const sub = document.createElement("p");
    sub.className = "empty-sub";
    sub.textContent = "Start detection from the popup to begin one.";
    empty.appendChild(sub);
    container.appendChild(empty);
    return;
  }

  countEl.textContent = `${sessions.length} session${sessions.length === 1 ? "" : "s"}`;
  for (const session of sessions) {
    container.appendChild(renderSession(session, () => void render()));
  }
}

exportJsonBtn.addEventListener("click", () => {
  void (async () => {
    const sessions = await listSessions();
    const payload = await Promise.all(
      sessions.map(async (s) => ({ session: s, events: await getSessionEvents(s.id) })),
    );
    downloadText(`countenance-export-${Date.now()}.json`, JSON.stringify(payload, null, 2), "application/json");
  })();
});

exportCsvBtn.addEventListener("click", () => {
  void (async () => {
    const sessions = await listSessions();
    const allEvents = await Promise.all(sessions.map(async (s) => ({ session: s, events: await getSessionEvents(s.id) })));
    const header = ["sessionId", "tabTitle", "sessionStartedAt", "sessionEndedAt", "eventTimestamp", "offsetSeconds", "speakerId", "label", "confidence"].join(",");
    const rows: string[] = [header];
    for (const { session, events } of allEvents) {
      for (const e of events) {
        const offset = Math.round((e.timestamp - session.startedAt) / 1000);
        rows.push(
          [
            csvEscape(session.id),
            csvEscape(session.tabTitle),
            String(session.startedAt),
            String(session.endedAt ?? ""),
            String(e.timestamp),
            String(offset),
            String(e.speakerId),
            csvEscape(e.label),
            String(e.confidence),
          ].join(","),
        );
      }
    }
    downloadText(`countenance-export-${Date.now()}.csv`, rows.join("\n"), "text/csv");
  })();
});

void render();
