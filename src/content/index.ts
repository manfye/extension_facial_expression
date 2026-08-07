import { colorForId } from "../lib/color";
import { emojiForExpression } from "../lib/emoji";
import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import {
  getDevMode,
  getOverlayStyle,
  onDevModeChange,
  onOverlayStyleChange,
  type OverlayStyle,
} from "../lib/settings";

const OVERLAY_ID = "facial-expression-overlay-canvas";
// How long the "just changed" pulse animation plays after a face's label changes.
const PULSE_DURATION_MS = 550;

let overlayStyle: OverlayStyle = "label";
let devMode = false;
let lastFaces: FaceExpression[] = [];

// Tracks when each face's label last changed, purely for the pulse animation below —
// separate from FaceTracker's own label-hold logic, which decides *when* a face is
// allowed to change label at all, not how that change is drawn.
interface FaceAnimState {
  label: string;
  changedAt: number;
}
const faceAnimState = new Map<number, FaceAnimState>();
let pulseRafHandle: number | null = null;

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

// Overshoot-then-settle easing, for a bouncy "pop" on the emoji overlay style.
function easeOutBack(t: number): number {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

/** Records label changes and returns whether any face is still mid-pulse. */
function updateAnimState(faces: FaceExpression[]): boolean {
  const now = performance.now();
  const activeIds = new Set(faces.map((face) => face.id));
  for (const id of faceAnimState.keys()) {
    if (!activeIds.has(id)) faceAnimState.delete(id);
  }

  let anyActive = false;
  for (const face of faces) {
    const prev = faceAnimState.get(face.id);
    if (!prev || prev.label !== face.label) {
      faceAnimState.set(face.id, { label: face.label, changedAt: now });
      anyActive = true;
    } else if (now - prev.changedAt < PULSE_DURATION_MS) {
      anyActive = true;
    }
  }
  return anyActive;
}

/** 1 right when a face's label changes, decaying to 0 over PULSE_DURATION_MS. */
function pulseFor(faceId: number): number {
  const state = faceAnimState.get(faceId);
  if (!state) return 0;
  const elapsed = performance.now() - state.changedAt;
  return Math.max(0, 1 - Math.min(1, elapsed / PULSE_DURATION_MS));
}

void getOverlayStyle().then((style) => {
  overlayStyle = style;
});
onOverlayStyleChange((style) => {
  overlayStyle = style;
  drawFaces(lastFaces); // re-render immediately with the new style, no need to wait for the next frame
});

void getDevMode().then((enabled) => {
  devMode = enabled;
});
onDevModeChange((enabled) => {
  devMode = enabled;
  drawFaces(lastFaces);
});

function getOverlayCanvas(): HTMLCanvasElement {
  let canvas = document.getElementById(OVERLAY_ID) as HTMLCanvasElement | null;
  if (canvas) return canvas;

  canvas = document.createElement("canvas");
  canvas.id = OVERLAY_ID;
  Object.assign(canvas.style, {
    position: "fixed",
    inset: "0",
    width: "100vw",
    height: "100vh",
    pointerEvents: "none",
    zIndex: "2147483647",
  });
  document.documentElement.appendChild(canvas);

  const resize = () => {
    const dpr = window.devicePixelRatio || 1;
    canvas!.width = Math.round(window.innerWidth * dpr);
    canvas!.height = Math.round(window.innerHeight * dpr);
    canvas!.style.width = `${window.innerWidth}px`;
    canvas!.style.height = `${window.innerHeight}px`;
    drawFaces(lastFaces);
  };
  resize();
  window.addEventListener("resize", resize);

  return canvas;
}

function drawLabelStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect, pulse: number): void {
  const color = colorForId(face.id);
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

  if (pulse > 0) {
    // Expanding, fading ring — a "ping" the instant the label changes — drawn outside
    // the box so it never obscures the face itself. Eased so it expands fast then
    // decelerates, rather than growing at a constant linear rate.
    const expand = easeOutCubic(1 - pulse) * 10;
    ctx.save();
    ctx.globalAlpha = pulse * 0.7;
    ctx.lineWidth = 3;
    ctx.strokeRect(rect.x - expand, rect.y - expand, rect.width + expand * 2, rect.height + expand * 2);
    ctx.restore();
  }

  ctx.font = "14px system-ui, sans-serif";
  ctx.textBaseline = "bottom";
  const text = `${face.label} (${Math.round(face.confidence * 100)}%)`;
  const metrics = ctx.measureText(text);
  const labelX = Math.max(0, Math.min(rect.x, window.innerWidth - metrics.width - 8));
  const labelY = rect.y < 18 ? rect.y + 18 : rect.y;
  ctx.fillStyle = color;
  ctx.fillRect(labelX, labelY - 18, metrics.width + 8, 18);
  ctx.fillStyle = "#0b0b0b";
  ctx.fillText(text, labelX + 4, labelY);
}

function drawEmojiStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect, pulse: number): void {
  // Small badge floating just above the head, not a giant icon covering the face.
  const fontSize = Math.min(40, Math.max(16, rect.width * 0.35));
  const centerX = rect.x + rect.width / 2;
  const centerY = Math.max(fontSize * 0.5, rect.y - fontSize * 0.5);
  // Bounces in with a slight overshoot right when the expression changes, settles to
  // its resting scale (1) once the pulse decays — makes a label swap feel alive
  // instead of the emoji just silently flipping to a different glyph.
  const scale = pulse > 0 ? easeOutBack(1 - pulse) : 1;

  ctx.save();
  ctx.translate(centerX, centerY);
  ctx.scale(scale, scale);
  ctx.font = `${fontSize}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emojiForExpression(face.label), 0, 0);
  ctx.restore();
}

// Dev-mode visualization of YuNet's raw 5-point output (eyes, nose, mouth corners) —
// lets you visually confirm what the detector is actually tracking, independent of the
// smoothed box or classifier result.
function drawKeypoints(ctx: CanvasRenderingContext2D, face: FaceExpression): void {
  ctx.fillStyle = colorForId(face.id);
  for (const point of face.keypoints) {
    ctx.beginPath();
    ctx.arc(point.x * window.innerWidth, point.y * window.innerHeight, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawFaces(faces: FaceExpression[]): void {
  lastFaces = faces;
  const canvas = getOverlayCanvas();
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const anyPulseActive = updateAnimState(faces);

  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

  for (const face of faces) {
    const rect = new DOMRect(
      face.box.x * window.innerWidth,
      face.box.y * window.innerHeight,
      face.box.width * window.innerWidth,
      face.box.height * window.innerHeight,
    );
    const pulse = pulseFor(face.id);

    if (overlayStyle === "emoji") {
      drawEmojiStyle(ctx, face, rect, pulse);
    } else {
      drawLabelStyle(ctx, face, rect, pulse);
    }

    if (devMode) drawKeypoints(ctx, face);
  }

  // Detection ticks land every ~200ms, too coarse for a smooth ~550ms pulse — so while
  // any face is still mid-pulse, keep redrawing on animation frames using the same
  // (unchanged) face data purely to advance the animation, and stop once it settles
  // rather than running a redraw loop forever.
  if (anyPulseActive && pulseRafHandle === null) {
    pulseRafHandle = requestAnimationFrame(() => {
      pulseRafHandle = null;
      drawFaces(lastFaces);
    });
  }
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage) => {
  if (message.type === "expression-results") {
    drawFaces(message.faces);
  } else if (message.type === "stop-detection") {
    lastFaces = [];
    faceAnimState.clear();
    if (pulseRafHandle !== null) {
      cancelAnimationFrame(pulseRafHandle);
      pulseRafHandle = null;
    }
    document.getElementById(OVERLAY_ID)?.remove();
  }
  return false;
});
