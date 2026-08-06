import { getSessionEvents, listSessions, type SessionSummary } from "../lib/session";

const container = document.getElementById("sessions") as HTMLDivElement;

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

function formatEventsTable(events: Awaited<ReturnType<typeof getSessionEvents>>, sessionStartedAt: number): HTMLElement {
  if (events.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No expression changes recorded.";
    return empty;
  }

  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  for (const heading of ["Time (+s)", "Speaker", "Expression", "Confidence"]) {
    const th = document.createElement("th");
    th.textContent = heading;
    headerRow.appendChild(th);
  }
  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const event of events) {
    const offsetSeconds = Math.max(0, Math.round((event.timestamp - sessionStartedAt) / 1000));
    const row = document.createElement("tr");
    const cells = [`+${offsetSeconds}s`, `#${event.speakerId}`, event.label, `${Math.round(event.confidence * 100)}%`];
    for (const text of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      row.appendChild(td);
    }
    tbody.appendChild(row);
  }
  table.appendChild(tbody);

  return table;
}

function renderSession(session: SessionSummary): HTMLElement {
  const wrapper = document.createElement("div");
  wrapper.className = "session";

  const header = document.createElement("div");
  header.className = "session-header";

  const info = document.createElement("div");

  const title = document.createElement("div");
  title.className = "session-title";
  title.textContent = session.tabTitle;
  info.appendChild(title);

  const meta = document.createElement("div");
  meta.className = "session-meta";
  const status = session.endedAt === null ? " · running" : "";
  meta.textContent = `${new Date(session.startedAt).toLocaleString()} · ${formatDuration(session.startedAt, session.endedAt)}${status}`;
  info.appendChild(meta);

  header.appendChild(info);
  wrapper.appendChild(header);

  const eventsContainer = document.createElement("div");
  eventsContainer.className = "events";
  wrapper.appendChild(eventsContainer);

  let loaded = false;
  header.addEventListener("click", () => {
    const isOpen = eventsContainer.classList.toggle("open");
    if (isOpen && !loaded) {
      loaded = true;
      void getSessionEvents(session.id).then((events) => {
        eventsContainer.appendChild(formatEventsTable(events, session.startedAt));
      });
    }
  });

  return wrapper;
}

async function render(): Promise<void> {
  const sessions = await listSessions();
  if (sessions.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No sessions recorded yet — start detection from the popup to begin one.";
    container.appendChild(empty);
    return;
  }
  for (const session of sessions) {
    container.appendChild(renderSession(session));
  }
}

void render();
