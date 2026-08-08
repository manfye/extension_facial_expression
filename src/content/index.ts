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
const PULSE_DURATION_MS = 550;
const FADE_DURATION_MS = 380;
const TEAR_SPAWN_MS = 420;
const STEAM_SPAWN_MS = 380;

let overlayStyle: OverlayStyle = "animated";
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
const fadingFaces = new Map<number, { face: FaceExpression; disappearedAt: number }>();
const enterState = new Map<number, number>(); // faceId -> first seen at
interface Particle {
  x: number;
  y: number;
  vy: number;
  life: number;
  maxLife: number;
  size: number;
  ax?: number;
  ay?: number;
  fall?: number;
}
const tearParticles = new Map<number, Particle[]>();
const steamParticles = new Map<number, Particle[]>();
const sparkleParticles = new Map<number, Particle[]>();
const sweatParticles = new Map<number, Particle[]>();
const disgustParticles = new Map<number, Particle[]>();
const starParticles = new Map<number, Particle[]>();
const neutralParticles = new Map<number, Particle[]>();
const lastTearSpawn = new Map<number, number>();
const lastSteamSpawn = new Map<number, number>();
const lastSparkleSpawn = new Map<number, number>();
const lastSweatSpawn = new Map<number, number>();
const lastDisgustSpawn = new Map<number, number>();
const lastStarSpawn = new Map<number, number>();
const lastNeutralSpawn = new Map<number, number>();

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}
function easeOutQuart(t: number): number {
  return 1 - Math.pow(1 - t, 4);
}
function easeOutExpo(t: number): number {
  return t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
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
  if (!enabled) document.getElementById("countenance-debug-preview")?.remove();
});
onDevModeChange((enabled) => {
  devMode = enabled;
  if (!enabled) document.getElementById("countenance-debug-preview")?.remove();
  drawFaces(lastFaces);
});

const DEBUG_PREVIEW_ID = "countenance-debug-preview";
function updateDebugPreview(dataUrl: string, label: string): void {
  if (!devMode) return;
  let wrap = document.getElementById(DEBUG_PREVIEW_ID) as HTMLDivElement | null;
  if (!wrap) {
    wrap = document.createElement("div");
    wrap.id = DEBUG_PREVIEW_ID;
    Object.assign(wrap.style, {
      position: "fixed",
      bottom: "12px",
      left: "12px",
      width: "112px",
      height: "112px",
      border: "2px solid white",
      borderRadius: "8px",
      overflow: "hidden",
      zIndex: "2147483647",
      background: "black",
      pointerEvents: "none",
      boxShadow: "0 2px 8px rgba(0,0,0,0.4)",
    } as Partial<CSSStyleDeclaration>);
    const img = document.createElement("img");
    img.id = `${DEBUG_PREVIEW_ID}-img`;
    Object.assign(img.style, { width: "100%", height: "100%", objectFit: "cover", display: "block" } as Partial<CSSStyleDeclaration>);
    const lab = document.createElement("div");
    lab.id = `${DEBUG_PREVIEW_ID}-label`;
    Object.assign(lab.style, {
      position: "absolute",
      bottom: "0",
      left: "0",
      right: "0",
      background: "rgba(0,0,0,0.65)",
      color: "white",
      font: "10px system-ui, sans-serif",
      textAlign: "center",
      padding: "2px 0",
    } as Partial<CSSStyleDeclaration>);
    wrap.appendChild(img);
    wrap.appendChild(lab);
    document.documentElement.appendChild(wrap);
  }
  const img = document.getElementById(`${DEBUG_PREVIEW_ID}-img`) as HTMLImageElement | null;
  const lab = document.getElementById(`${DEBUG_PREVIEW_ID}-label`) as HTMLDivElement | null;
  if (img) img.src = dataUrl;
  if (lab) lab.textContent = `112→${label}`;
  wrap.style.display = "block";
}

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

function drawLabelStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect, pulse: number, enter: number): void {
  const color = colorForId(face.id);
  // Entrance: scale from 0.92 + fade
  const enterScale = enter < 1 ? 0.92 + easeOutQuart(enter) * 0.08 : 1;
  const enterAlpha = enter < 1 ? easeOutQuart(enter) : 1;
  ctx.save();
  if (enterScale !== 1) {
    const cx = rect.x + rect.width / 2;
    const cy = rect.y + rect.height / 2;
    ctx.translate(cx, cy);
    ctx.scale(enterScale, enterScale);
    ctx.translate(-cx, -cy);
  }
  ctx.globalAlpha *= enterAlpha;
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
    const expand = easeOutQuart(1 - pulse) * 10;
    ctx.save();
    ctx.globalAlpha = pulse * 0.55;
    ctx.lineWidth = 3;
    // pulse is faster out (75% of enter)
    ctx.strokeRect(rect.x - expand, rect.y - expand, rect.width + expand * 2, rect.height + expand * 2);
    ctx.restore();
  }
  ctx.restore();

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

function drawEmojiStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect, pulse: number, enter: number): void {
  const fontSize = Math.min(40, Math.max(16, rect.width * 0.35));
  let centerX = rect.x + rect.width / 2;
  let centerY = rect.y - fontSize * 0.6;
  // If head near top, place below the box instead of clipping off-screen
  if (centerY < fontSize) centerY = rect.y + rect.height + fontSize * 0.7;
  // Clamp to viewport with padding, avoid bottom toolbar (80px)
  centerX = Math.max(fontSize * 0.6, Math.min(centerX, window.innerWidth - fontSize * 0.6));
  centerY = Math.max(fontSize * 0.6, Math.min(centerY, window.innerHeight - 70 - fontSize * 0.6));
  // Entrance: fade + slide up 8px
  const enterY = enter < 1 ? (1 - easeOutQuart(enter)) * 8 : 0;
  const enterA = enter < 1 ? easeOutQuart(enter) : 1;
  // Bounces in with a slight overshoot right when the expression changes, settles to
  // its resting scale (1) once the pulse decays — makes a label swap feel alive
  // instead of the emoji just silently flipping to a different glyph.
  const scale = pulse > 0 ? easeOutBack(1 - pulse) : 1;

  ctx.save();
  ctx.translate(centerX, centerY + enterY);
  ctx.scale(scale, scale);
  ctx.globalAlpha *= enterA;
  ctx.font = `${fontSize}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emojiForExpression(face.label), 0, 0);
  ctx.restore();
}

function drawTearShape(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, alpha: number): void {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = "#5ab0ff";
  ctx.strokeStyle = "rgba(90,176,255,0.9)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, y - size * 0.6);
  ctx.bezierCurveTo(x + size * 0.5, y - size * 0.2, x + size * 0.4, y + size * 0.7, x, y + size);
  ctx.bezierCurveTo(x - size * 0.4, y + size * 0.7, x - size * 0.5, y - size * 0.2, x, y - size * 0.6);
  ctx.closePath();
  ctx.fill();
  // highlight
  ctx.fillStyle = "rgba(255,255,255,0.7)";
  ctx.beginPath();
  ctx.ellipse(x - size * 0.18, y - size * 0.1, size * 0.12, size * 0.18, -0.3, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawSteamPuff(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, alpha: number): void {
  ctx.save();
  ctx.globalAlpha = alpha * 0.85;
  ctx.fillStyle = "#e8e8e8";
  ctx.strokeStyle = "rgba(200,200,200,0.6)";
  ctx.lineWidth = 1;
  const r = size * 0.5;
  ctx.beginPath();
  ctx.arc(x, y, r * 0.9, 0, Math.PI * 2);
  ctx.arc(x - r * 0.6, y + r * 0.3, r * 0.7, 0, Math.PI * 2);
  ctx.arc(x + r * 0.6, y + r * 0.3, r * 0.7, 0, Math.PI * 2);
  ctx.arc(x, y - r * 0.5, r * 0.6, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawSparkle(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, alpha: number, rotation: number): void {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.translate(x, y);
  ctx.rotate(rotation);
  ctx.fillStyle = "#ffdd33";
  ctx.strokeStyle = "#ffcc00";
  ctx.lineWidth = 1;
  // 4-point star
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const r = i % 2 === 0 ? size * 0.5 : size * 0.22;
    const a = (i * Math.PI) / 4;
    ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawSweatDrop(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, alpha: number): void {
  // similar to tear but lighter and with different highlight
  drawTearShape(ctx, x, y, size, alpha * 0.9);
}

function drawDisgustPuff(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, alpha: number): void {
  ctx.save();
  ctx.globalAlpha = alpha * 0.8;
  ctx.fillStyle = "#7ac47a";
  const r = size * 0.5;
  ctx.beginPath();
  ctx.arc(x, y, r * 0.85, 0, Math.PI * 2);
  ctx.arc(x - r * 0.5, y + r * 0.2, r * 0.65, 0, Math.PI * 2);
  ctx.arc(x + r * 0.5, y + r * 0.2, r * 0.65, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// Dev-mode visualization of YuNet's raw 5-point output (eyes, nose, mouth corners) —
function drawKeypoints(ctx: CanvasRenderingContext2D, face: FaceExpression): void {
  ctx.fillStyle = colorForId(face.id);
  for (const point of face.keypoints) {
    ctx.beginPath();
    ctx.arc(point.x * window.innerWidth, point.y * window.innerHeight, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawFaces(faces: FaceExpression[]): void {
  const now = performance.now();
  const incomingIds = new Set(faces.map((f) => f.id));
  for (const prev of lastFaces) {
    if (!incomingIds.has(prev.id) && !fadingFaces.has(prev.id)) {
      fadingFaces.set(prev.id, { face: prev, disappearedAt: now });
    }
  }
  for (const id of [...fadingFaces.keys()]) {
    if (incomingIds.has(id)) fadingFaces.delete(id);
  }
  lastFaces = faces;

  const canvas = getOverlayCanvas();
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Track enter for new faces (300ms fade + scale)
  for (const f of faces) if (!enterState.has(f.id)) enterState.set(f.id, now);
  for (const id of [...enterState.keys()]) if (!incomingIds.has(id) && !fadingFaces.has(id)) enterState.delete(id);
  const enterFor = (id: number): number => {
    if (reduceMotion) return 1;
    const t0 = enterState.get(id);
    if (t0 === undefined) return 1;
    return Math.min(1, (now - t0) / 300);
  };

  const anyPulseActive = updateAnimState(faces);
  const reduceMotion = prefersReducedMotion();

  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

  const drawFaceWithAlpha = (face: FaceExpression, rect: DOMRect, alpha: number, pulse: number): void => {
    const enter = enterFor(face.id);
    ctx.save();
    ctx.globalAlpha = alpha;
    if (overlayStyle === "animated") {
      // No box/label in animated — only particles below
    } else if (overlayStyle === "emoji") {
      drawEmojiStyle(ctx, face, rect, pulse, enter);
    } else {
      drawLabelStyle(ctx, face, rect, pulse, enter);
    }
    ctx.restore();
    if (devMode) {
      ctx.save();
      ctx.globalAlpha = alpha;
      drawKeypoints(ctx, face);
      ctx.restore();
    }
    // Expression extras — only in animated mode, respects reduced motion
    if (!reduceMotion && overlayStyle === "animated") {
      // --- sad: improvised — wobble eye welling + glistening trail + splash + soft blue halo ---
      if (face.label === "sad") {
        let list = tearParticles.get(face.id) ?? [];
        const lastSpawn = lastTearSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > TEAR_SPAWN_MS) {
          const side = (list.length % 2 === 0 ? -1 : 1) as number;
          const ax = 0.30 + side * 0.14; // a bit wider, more cartoon
          const ay = 0.34; // start higher (under eye)
          const p: Particle = {
            x: 0,
            y: 0,
            vy: 0.28 + Math.random() * 0.22,
            life: 1,
            maxLife: 1,
            size: Math.max(7, rect.width * 0.095),
            ax,
            ay,
            fall: 0,
          } as Particle & { sway?: number; stretch?: number; splash?: number };
          (p as unknown as { sway: number }).sway = side * (0.6 + Math.random() * 0.4);
          (p as unknown as { stretch: number }).stretch = 1;
          p.x = rect.x + ax * rect.width;
          p.y = rect.y + ay * rect.height;
          list.push(p);
          lastTearSpawn.set(face.id, now);
          tearParticles.set(face.id, list);
        }
        list = tearParticles.get(face.id) ?? [];
        // soft blue halo / rain cloud puff above head
        const haloAlpha = alpha * 0.18;
        ctx.save();
        ctx.globalAlpha = haloAlpha;
        ctx.fillStyle = "#7eb8ff";
        ctx.shadowColor = "#7eb8ff";
        ctx.shadowBlur = 18;
        const hx = rect.x + rect.width / 2;
        const hy = rect.y + rect.height * 0.18;
        ctx.beginPath();
        ctx.ellipse(hx, hy, rect.width * 0.42, rect.height * 0.14, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        // tiny cloud above head (3 puffs)
        ctx.save();
        ctx.globalAlpha = alpha * 0.42;
        ctx.fillStyle = "#e6eef8";
        ctx.strokeStyle = "rgba(180,200,220,0.9)";
        ctx.lineWidth = 1;
        const cx = rect.x + rect.width / 2;
        const cy = rect.y - rect.height * 0.10;
        const cr = rect.width * 0.18;
        ctx.beginPath();
        ctx.arc(cx - cr * 0.55, cy + 4, cr * 0.7, 0, Math.PI * 2);
        ctx.arc(cx + cr * 0.55, cy + 4, cr * 0.7, 0, Math.PI * 2);
        ctx.arc(cx, cy - cr * 0.18, cr * 0.85, 0, Math.PI * 2);
        ctx.arc(cx, cy + 6, cr * 0.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        // eye welling glint before first drop (when list small)
        if (list.length < 2) {
          const glintAlpha = alpha * (0.5 + Math.sin(now * 0.008) * 0.2);
          ctx.save();
          ctx.globalAlpha = glintAlpha;
          ctx.fillStyle = "rgba(140,190,255,0.9)";
          for (const side of [-1, 1] as const) {
            const gx = rect.x + (0.30 + side * 0.14) * rect.width;
            const gy = rect.y + 0.36 * rect.height;
            ctx.beginPath();
            ctx.arc(gx, gy - 2, 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = "rgba(255,255,255,0.95)";
            ctx.beginPath();
            ctx.arc(gx - 0.8, gy - 2.6, 1.1, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = "rgba(140,190,255,0.9)";
          }
          ctx.restore();
        }
        const next: Particle[] = [];
        for (const p of list) {
          const ax = p.ax ?? 0.32;
          const ay = p.ay ?? 0.38;
          const sway = (p as unknown as { sway?: number }).sway ?? 0;
          p.fall = (p.fall ?? 0) + p.vy * 0.95;
          p.vy += 0.022; // slightly faster gravity
          p.life -= 0.0105;
          // stretch grows with speed for cartoon "teardrop tail"
          (p as unknown as { stretch: number }).stretch = 1 + Math.min(0.55, p.vy * 2.2);
          const prevX = p.x;
          const prevY = p.y;
          // sticky recompute + gentle sway + tiny tremble
          p.x = rect.x + ax * rect.width + Math.sin(now * 0.005 + ax * 12) * (0.7 + Math.abs(sway) * 0.4) + Math.sin(now * 0.02) * 0.2;
          p.y = rect.y + ay * rect.height + (p.fall ?? 0);
          const nearChin = p.y > rect.y + rect.height - 6;
          if (p.life > 0 && p.y < rect.y + rect.height + 22) {
            const a = p.life * alpha;
            // trailing glisten line
            if (!nearChin) {
              ctx.save();
              ctx.globalAlpha = a * 0.28;
              ctx.strokeStyle = "#a8d0ff";
              ctx.lineWidth = 2;
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(prevX, prevY - p.size * 0.3);
              ctx.lineTo(p.x, p.y - p.size * 0.55);
              ctx.stroke();
              // second shimmer
              ctx.globalAlpha = a * 0.14;
              ctx.strokeStyle = "white";
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(prevX + 1, prevY);
              ctx.lineTo(p.x + 1, p.y - 4);
              ctx.stroke();
              ctx.restore();
            }
            // splash ripple at chin
            if (nearChin) {
              const t = Math.min(1, (p.fall ?? 0) / (rect.height * 0.62));
              const splash = 1 - t * 0.6;
              if (p.life > 0.25) {
                ctx.save();
                ctx.globalAlpha = a * 0.45 * splash;
                ctx.strokeStyle = "#7eb8ff";
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                const sx = p.x;
                const sy = rect.y + rect.height - 2;
                ctx.ellipse(sx, sy, 10 + (1 - p.life) * 14, 3 + (1 - p.life) * 4, 0, 0, Math.PI * 2);
                ctx.stroke();
                ctx.restore();
                // tiny bounce droplets
                if (Math.random() > 0.88) {
                  ctx.save();
                  ctx.globalAlpha = a * 0.55;
                  ctx.fillStyle = "#8ec2ff";
                  ctx.beginPath();
                  ctx.arc(sx + (Math.random() - 0.5) * 10, sy - 4 - Math.random() * 6, 1.4, 0, Math.PI * 2);
                  ctx.fill();
                  ctx.restore();
                }
              }
            }
            // stretch the tear shape vertically as it accelerates
            ctx.save();
            const stretch = (p as unknown as { stretch?: number }).stretch ?? 1;
            ctx.translate(p.x, p.y);
            ctx.scale(1, stretch);
            ctx.translate(-p.x, -p.y);
            drawTearShape(ctx, p.x, p.y - (stretch - 1) * p.size * 0.35, p.size, a);
            ctx.restore();
            // extra sparkle on tail
            if (!nearChin && p.life > 0.5) {
              ctx.save();
              ctx.globalAlpha = a * 0.55;
              ctx.fillStyle = "white";
              ctx.beginPath();
              ctx.arc(p.x - p.size * 0.18, p.y - p.size * 0.45, 1.2, 0, Math.PI * 2);
              ctx.fill();
              ctx.restore();
            }
            next.push(p);
          }
        }
        tearParticles.set(face.id, next);
      } else {
        tearParticles.delete(face.id);
        lastTearSpawn.delete(face.id);
      }
      // --- angry: rising steam ---
      if (face.label === "angry") {
        const list = steamParticles.get(face.id) ?? [];
        const lastSpawn = lastSteamSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > STEAM_SPAWN_MS) {
          for (let i = 0; i < 2; i++) {
            const x = rect.x + rect.width * (0.22 + i * 0.56);
            const y = rect.y - 6;
            list.push({ x, y, vy: -0.9 - Math.random() * 0.5, life: 1, maxLife: 1, size: Math.max(10, rect.width * 0.18) });
          }
          lastSteamSpawn.set(face.id, now);
          steamParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        for (const p of list) {
          p.y += p.vy;
          p.x += (Math.random() - 0.5) * 0.7;
          p.vy -= 0.02;
          p.life -= 0.018;
          p.size *= 1.006;
          if (p.life > 0) {
            const a = p.life * alpha * 0.9;
            drawSteamPuff(ctx, p.x, p.y, p.size, a);
            next.push(p);
          }
        }
        steamParticles.set(face.id, next);
      } else {
        steamParticles.delete(face.id);
        lastSteamSpawn.delete(face.id);
      }
      // --- happy: confetti clearly ABOVE head, more obvious ---
      if (face.label === "happy") {
        const list = sparkleParticles.get(face.id) ?? [];
        const lastSpawn = lastSparkleSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > 240) {
          for (let i = 0; i < 5; i++) {
            const spread = (i / 5 - 0.5) * rect.width * 1.1;
            const x = rect.x + rect.width / 2 + spread + (Math.random() - 0.5) * rect.width * 0.15;
            const y = rect.y - rect.height * 0.12 - Math.random() * rect.height * 0.18;
            const colors = ["#ffdd33", "#ff4d6d", "#4ecdc4", "#a78bfa", "#34d399"];
            const p: Particle = { x, y, vy: -0.9 - Math.random() * 0.9, life: 1, maxLife: 1, size: 7 + Math.random() * 7.5 } as Particle & { color?: string; rot?: number; vx?: number };
            (p as unknown as { color: string }).color = colors[i % colors.length]!;
            (p as unknown as { rot: number }).rot = Math.random() * Math.PI * 2;
            (p as unknown as { vx: number }).vx = (Math.random() - 0.5) * 1.2;
            list.push(p);
          }
          lastSparkleSpawn.set(face.id, now);
          sparkleParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        for (const p of list) {
          const vx = (p as unknown as { vx: number }).vx ?? 0;
          p.x += vx;
          p.y += p.vy;
          p.vy += 0.06;
          p.life -= 0.016;
          (p as unknown as { rot: number }).rot = ((p as unknown as { rot: number }).rot ?? 0) + 0.18;
          if (p.life > 0) {
            const col = (p as unknown as { color: string }).color ?? "#ffdd33";
            const a = p.life * alpha;
            // confetti rectangle
            ctx.save();
            ctx.globalAlpha = a;
            ctx.translate(p.x, p.y);
            ctx.rotate((p as unknown as { rot: number }).rot ?? 0);
            ctx.fillStyle = col;
            ctx.shadowColor = col;
            ctx.shadowBlur = 6;
            ctx.fillRect(-p.size / 2, -p.size / 4, p.size, p.size * 0.7);
            ctx.restore();
            // sparkle overlay
            drawSparkle(ctx, p.x, p.y, p.size * 0.5, a * 0.9, p.life * 9);
            next.push(p);
          }
        }
        sparkleParticles.set(face.id, next);
      } else {
        sparkleParticles.delete(face.id);
        lastSparkleSpawn.delete(face.id);
      }
      // --- fearful: sweat shower + shake outline (more fun) ---
      if (face.label === "fearful") {
        const list = sweatParticles.get(face.id) ?? [];
        const lastSpawn = lastSweatSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > 380) {
          const x = rect.x + rect.width * 0.75;
          const y = rect.y + rect.height * 0.22;
          list.push({ x, y, vy: rect.height * 0.0025, life: 1, maxLife: 1, size: Math.max(6, rect.width * 0.075) });
          if (Math.random() > 0.6) {
            list.push({ x: rect.x + rect.width * 0.28, y: rect.y + rect.height * 0.3, vy: rect.height * 0.002, life: 1, maxLife: 1, size: Math.max(5, rect.width * 0.06) });
          }
          lastSweatSpawn.set(face.id, now);
          sweatParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        const shakeX = Math.sin(now * 0.03) * rect.width * 0.015;
        const shakeY = Math.cos(now * 0.04) * rect.height * 0.008;
        for (const p of list) {
          p.y += p.vy * 16;
          p.x += shakeX * 0.3;
          p.vy += 0.14;
          p.life -= 0.013;
          if (p.life > 0 && p.y < rect.y + rect.height + 12) {
            drawSweatDrop(ctx, p.x + shakeX, p.y + shakeY, p.size, p.life * alpha);
            next.push(p);
          }
        }
        sweatParticles.set(face.id, next);
        ctx.save();
        ctx.globalAlpha = alpha * 0.35;
        ctx.strokeStyle = "#88c0ff";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(rect.x + shakeX, rect.y + shakeY, rect.width, rect.height);
        ctx.restore();
      } else {
        sweatParticles.delete(face.id);
        lastSweatSpawn.delete(face.id);
      }
      // --- disgust: green puff near mouth ---
      if (face.label === "disgust") {
        const list = disgustParticles.get(face.id) ?? [];
        const lastSpawn = lastDisgustSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > 350) {
          const x = rect.x + rect.width * 0.5;
          const y = rect.y + rect.height * 0.88;
          list.push({ x: x - 10, y, vy: -0.8 - Math.random() * 0.5, life: 1, maxLife: 1, size: Math.max(9, rect.width * 0.17) });
          list.push({ x: x + 10, y: y + 4, vy: -0.7 - Math.random() * 0.4, life: 1, maxLife: 1, size: Math.max(7, rect.width * 0.13) });
          lastDisgustSpawn.set(face.id, now);
          disgustParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        for (const p of list) {
          p.y += p.vy;
          p.x += Math.sin(now * 0.01 + p.x) * 0.6;
          p.vy -= 0.01;
          p.life -= 0.019;
          p.size *= 1.007;
          if (p.life > 0) {
            drawDisgustPuff(ctx, p.x, p.y, p.size, p.life * alpha);
            ctx.save();
            ctx.globalAlpha = p.life * alpha * 0.5;
            ctx.strokeStyle = "#6a9e6a";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(p.x - 6, p.y - 4);
            ctx.quadraticCurveTo(p.x, p.y - 10, p.x + 6, p.y - 3);
            ctx.stroke();
            ctx.restore();
            next.push(p);
          }
        }
        disgustParticles.set(face.id, next);
      } else {
        disgustParticles.delete(face.id);
        lastDisgustSpawn.delete(face.id);
      }
      // --- surprised removed (6-class) — "!" burst kept for fearful only ---
      // Product is 6-class (no surprised output), 7th logit kept only as temporal feature. Surprised normalized to uncertain at source.
      if (face.label === "fearful") {
        const list = starParticles.get(face.id) ?? [];
        const lastSpawn = lastStarSpawn.get(face.id) ?? 0;
        const isFearful = true; // only fearful reaches here now
        // burst every 450ms for fearful (more urgent)
        if (now - lastSpawn > 450 && list.length === 0) {
          const cx = rect.x + rect.width / 2;
          const cy = rect.y - rect.height * 0.22; // well above forehead, not on eye
          for (let i = 0; i < 9; i++) {
            const angle = (i / 9) * Math.PI * 2 + Math.random() * 0.2;
            const dist = rect.width * 0.45;
            list.push({ x: cx + Math.cos(angle) * dist * 0.45, y: cy + Math.sin(angle) * dist * 0.28, vy: -0.6 - Math.random() * 0.9, life: 1, maxLife: 1, size: 9 + Math.random() * 6 } as unknown as Particle);
            (list[list.length - 1] as unknown as { vx: number }).vx = Math.cos(angle) * 1.2;
          }
          // center "!" — smaller + tremble for fearful
          const centerSize = rect.width * 0.24;
          const centerText = "!";
          list.push({ x: cx, y: cy - 4, vy: -0.4, life: 1, maxLife: 1, size: centerSize } as Particle & { tremble?: number; text?: string });
          (list[list.length - 1] as unknown as { tremble: number }).tremble = isFearful ? 1 : 0;
          (list[list.length - 1] as unknown as { text: string }).text = centerText;
          lastStarSpawn.set(face.id, now);
          starParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        for (const p of list) {
          const vx = (p as unknown as { vx: number }).vx ?? 0;
          const tremble = (p as unknown as { tremble?: number }).tremble ?? 0;
          p.x += vx + (tremble ? (Math.random() - 0.5) * 1.8 : 0);
          p.y += p.vy;
          p.vy += 0.07;
          p.life -= 0.022;
          if (p.life > 0) {
            if (p.size > rect.width * 0.18) {
              const text = (p as unknown as { text?: string }).text ?? "!";
              ctx.save();
              ctx.globalAlpha = p.life * alpha;
              ctx.fillStyle = "#a78bfa"; // purple fearful
              ctx.strokeStyle = "white";
              ctx.lineWidth = 2;
              ctx.font = `900 ${p.size}px system-ui`;
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              if (tremble) ctx.translate((Math.random() - 0.5) * 1.2, 0);
              ctx.strokeText(text, p.x, p.y);
              ctx.fillText(text, p.x, p.y);
              ctx.restore();
            } else {
              drawSparkle(ctx, p.x, p.y, p.size, p.life * alpha, p.life * 6 + (p.x % 4));
            }
            next.push(p);
          }
        }
        starParticles.set(face.id, next);
        if (next.length === 0) lastStarSpawn.delete(face.id);
      } else {
        starParticles.delete(face.id);
        lastStarSpawn.delete(face.id);
      }
      // neutral: very subtle breathing dot (toned down)
      if (face.label === "neutral") {
        const list = neutralParticles.get(face.id) ?? [];
        const lastSpawn = lastNeutralSpawn.get(face.id) ?? 0;
        if (now - lastSpawn > 1400) {
          const x = rect.x + rect.width * 0.5;
          const y = rect.y + rect.height * 0.62;
          list.push({ x, y, vy: -0.22 - Math.random() * 0.15, life: 1, maxLife: 1, size: 1.6 + Math.random() * 1.4 });
          lastNeutralSpawn.set(face.id, now);
          neutralParticles.set(face.id, list);
        }
        const next: Particle[] = [];
        for (const p of list) {
          p.y += p.vy;
          p.life -= 0.012;
          if (p.life > 0) {
            ctx.save();
            ctx.globalAlpha = p.life * alpha * 0.32;
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
            next.push(p);
          }
        }
        neutralParticles.set(face.id, next);
      } else {
        neutralParticles.delete(face.id);
        lastNeutralSpawn.delete(face.id);
      }
    } else {
      // not animated — clear all particles
      tearParticles.delete(face.id);
      steamParticles.delete(face.id);
      sparkleParticles.delete(face.id);
      sweatParticles.delete(face.id);
      disgustParticles.delete(face.id);
      starParticles.delete(face.id);
      neutralParticles.delete(face.id);
      lastNeutralSpawn.delete(face.id);
    }
  };

  for (const face of faces) {
    const rect = new DOMRect(
      face.box.x * window.innerWidth,
      face.box.y * window.innerHeight,
      face.box.width * window.innerWidth,
      face.box.height * window.innerHeight,
    );
    const pulse = pulseFor(face.id);
    drawFaceWithAlpha(face, rect, 1, pulse);
  }
  // Fading ghost boxes
  let hasFading = false;
  for (const [id, entry] of fadingFaces) {
    const elapsed = now - entry.disappearedAt;
    const t = elapsed / FADE_DURATION_MS;
    if (t >= 1) {
      fadingFaces.delete(id);
      tearParticles.delete(id);
      steamParticles.delete(id);
      sparkleParticles.delete(id);
      sweatParticles.delete(id);
      disgustParticles.delete(id);
      starParticles.delete(id);
      neutralParticles.delete(id);
      lastNeutralSpawn.delete(id);
      continue;
    }
    hasFading = true;
    const alpha = 1 - t;
    const eased = 1 - Math.pow(t, 2);
    const rect = new DOMRect(
      entry.face.box.x * window.innerWidth,
      entry.face.box.y * window.innerHeight,
      entry.face.box.width * window.innerWidth,
      entry.face.box.height * window.innerHeight,
    );
    // shrink slightly while fading
    const cx = rect.x + rect.width / 2;
    const cy = rect.y + rect.height / 2;
    const scale = 0.92 + eased * 0.08;
    const fadedRect = new DOMRect(cx - (rect.width * scale) / 2, cy - (rect.height * scale) / 2, rect.width * scale, rect.height * scale);
    drawFaceWithAlpha(entry.face, fadedRect, alpha * 0.9, 0);
  }

  const hasParticles = [...tearParticles.values(), ...steamParticles.values(), ...sparkleParticles.values(), ...sweatParticles.values(), ...disgustParticles.values(), ...starParticles.values(), ...neutralParticles.values()].some((arr) => arr.length > 0);
  // Detection ticks land every ~200ms, too coarse for a smooth ~550ms pulse/380ms fade
  // or particle fall — so while any animation is active, keep redrawing on rAF
  if ((anyPulseActive || hasFading || hasParticles) && pulseRafHandle === null) {
    pulseRafHandle = requestAnimationFrame(() => {
      pulseRafHandle = null;
      drawFaces(lastFaces);
    });
  }
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage & { type: string }) => {
  if ((message as { type: string }).type === "ping") {
    return false;
  }
  if (message.type === "expression-results") {
    drawFaces(message.faces);
  } else if (message.type === "debug-classifier-image") {
    updateDebugPreview(message.dataUrl, message.label);
  } else if (message.type === "stop-detection") {
    lastFaces = [];
    faceAnimState.clear();
    if (pulseRafHandle !== null) {
      cancelAnimationFrame(pulseRafHandle);
      pulseRafHandle = null;
    }
    document.getElementById(OVERLAY_ID)?.remove();
    document.getElementById(DEBUG_PREVIEW_ID)?.remove();
  }
  return false;
});
