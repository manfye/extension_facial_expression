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
function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function pulseFor(faceId: number): number {
  if (prefersReducedMotion()) return 0;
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
  // High-contrast double stroke for colorblind / low-vision
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = "rgba(0,0,0,0.55)";
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
  ctx.restore();
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

  if (pulse > 0) {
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
  const pad = 4;
  const labelW = metrics.width + 8;
  const labelH = 18;
  // Clamp X inside viewport with padding
  const labelX = Math.max(pad, Math.min(rect.x, window.innerWidth - labelW - pad));
  // Y: prefer above box, but if box near top push below; if near bottom toolbar (80px), pull above box
  let labelY: number;
  if (rect.y < labelH + pad * 2) {
    labelY = rect.y + rect.height + labelH;
    // If below would overflow bottom toolbar, keep above instead
    if (labelY > window.innerHeight - 70) labelY = Math.max(labelH + pad, rect.y);
    // Clamp to viewport
    labelY = Math.min(labelY, window.innerHeight - pad);
  } else {
    labelY = rect.y;
    // If label would be hidden under bottom toolbar, shift above box edge
    if (labelY > window.innerHeight - 70 - labelH) labelY = rect.y;
    labelY = Math.max(labelH + pad, Math.min(labelY, window.innerHeight - pad));
  }
  ctx.fillStyle = color;
  ctx.fillRect(labelX, labelY - labelH, labelW, labelH);
  ctx.fillStyle = "#0b0b0b";
  ctx.fillText(text, labelX + 4, labelY - 2);
}

function drawEmojiStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect, pulse: number): void {
  const fontSize = Math.min(40, Math.max(16, rect.width * 0.35));
  let centerX = rect.x + rect.width / 2;
  let centerY = rect.y - fontSize * 0.6;
  // If head near top, place below the box instead of clipping off-screen
  if (centerY < fontSize) centerY = rect.y + rect.height + fontSize * 0.7;
  // Clamp to viewport with padding, avoid bottom toolbar (80px)
  centerX = Math.max(fontSize * 0.6, Math.min(centerX, window.innerWidth - fontSize * 0.6));
  centerY = Math.max(fontSize * 0.6, Math.min(centerY, window.innerHeight - 70 - fontSize * 0.6));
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

function getVideoContentRect(): DOMRect | null {
  const videos = Array.from(document.querySelectorAll("video")) as HTMLVideoElement[];
  if (videos.length === 0) return null;
  let best: HTMLVideoElement | null = null;
  let bestArea = 0;
  for (const v of videos) {
    const rect = v.getBoundingClientRect();
    const area = rect.width * rect.height;
    const visible = rect.width > 80 && rect.height > 80 && v.readyState >= 2 && rect.top < window.innerHeight && rect.bottom > 0;
    if (visible && area > bestArea) {
      bestArea = area;
      best = v;
    }
  }
  if (!best) return null;
  const rect = best.getBoundingClientRect();
  const vw = best.videoWidth;
  const vh = best.videoHeight;
  if (!vw || !vh) return rect;
  const videoRatio = vw / vh;
  const rectRatio = rect.width / rect.height;
  let contentWidth: number, contentHeight: number, contentLeft: number, contentTop: number;
  if (videoRatio > rectRatio) {
    contentWidth = rect.width;
    contentHeight = rect.width / videoRatio;
    contentLeft = rect.left;
    contentTop = rect.top + (rect.height - contentHeight) / 2;
  } else {
    contentWidth = rect.height * videoRatio;
    contentHeight = rect.height;
    contentLeft = rect.left + (rect.width - contentWidth) / 2;
    contentTop = rect.top;
  }
  return new DOMRect(contentLeft, contentTop, contentWidth, contentHeight);
}

// Dev-mode visualization of YuNet's raw 5-point output (eyes, nose, mouth corners) —
function drawKeypoints(ctx: CanvasRenderingContext2D, face: FaceExpression, videoRect: DOMRect | null): void {
  ctx.fillStyle = colorForId(face.id);
  const base = videoRect ?? new DOMRect(0, 0, window.innerWidth, window.innerHeight);
  for (const point of face.keypoints) {
    ctx.beginPath();
    ctx.arc(base.x + point.x * base.width, base.y + point.y * base.height, 3, 0, Math.PI * 2);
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

  const videoRect = getVideoContentRect();
  const base = videoRect ?? new DOMRect(0, 0, window.innerWidth, window.innerHeight);

  for (const face of faces) {
    const rect = new DOMRect(
      base.x + face.box.x * base.width,
      base.y + face.box.y * base.height,
      face.box.width * base.width,
      face.box.height * base.height,
    );
    const pulse = pulseFor(face.id);

    if (overlayStyle === "emoji") {
      drawEmojiStyle(ctx, face, rect, pulse);
    } else {
      drawLabelStyle(ctx, face, rect, pulse);
    }

    if (devMode) drawKeypoints(ctx, face, videoRect);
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
