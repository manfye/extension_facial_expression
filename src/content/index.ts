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

let overlayStyle: OverlayStyle = "label";
let devMode = false;
let lastFaces: FaceExpression[] = [];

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
    canvas!.width = window.innerWidth;
    canvas!.height = window.innerHeight;
    drawFaces(lastFaces);
  };
  resize();
  window.addEventListener("resize", resize);

  return canvas;
}

// Stable per-face color (via id from FaceTracker) so, with multiple faces on
// screen, each one keeps a consistent color across frames instead of colors
// reassigning arbitrarily every tick.
function colorForFaceId(id: number): string {
  const hue = (id * 137.508) % 360; // golden-angle spacing keeps adjacent ids visually distinct
  return `hsl(${hue}, 85%, 55%)`;
}

function drawLabelStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect): void {
  const color = colorForFaceId(face.id);
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

  ctx.font = "14px system-ui, sans-serif";
  ctx.textBaseline = "bottom";
  const text = `${face.label} (${Math.round(face.confidence * 100)}%)`;
  const metrics = ctx.measureText(text);
  ctx.fillStyle = color;
  ctx.fillRect(rect.x, rect.y - 18, metrics.width + 8, 18);
  ctx.fillStyle = "#0b0b0b";
  ctx.fillText(text, rect.x + 4, rect.y);
}

function drawEmojiStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect): void {
  const fontSize = Math.max(16, rect.height * 0.9);
  ctx.font = `${fontSize}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emojiForExpression(face.label), rect.x + rect.width / 2, rect.y + rect.height / 2);
  ctx.textAlign = "start"; // restore defaults other draw calls this pass rely on
  ctx.textBaseline = "alphabetic";
}

// Dev-mode visualization of MediaPipe's raw FaceDetector output (eyes, nose, mouth,
// ear tragions) — lets you visually confirm what the detector is actually tracking,
// independent of the smoothed box or classifier result.
function drawKeypoints(ctx: CanvasRenderingContext2D, face: FaceExpression, canvas: HTMLCanvasElement): void {
  ctx.fillStyle = colorForFaceId(face.id);
  for (const point of face.keypoints) {
    ctx.beginPath();
    ctx.arc(point.x * canvas.width, point.y * canvas.height, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawFaces(faces: FaceExpression[]): void {
  lastFaces = faces;
  const canvas = getOverlayCanvas();
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const face of faces) {
    const rect = new DOMRect(
      face.box.x * canvas.width,
      face.box.y * canvas.height,
      face.box.width * canvas.width,
      face.box.height * canvas.height,
    );

    if (overlayStyle === "emoji") {
      drawEmojiStyle(ctx, face, rect);
    } else {
      drawLabelStyle(ctx, face, rect);
    }

    if (devMode) drawKeypoints(ctx, face, canvas);
  }
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage) => {
  if (message.type === "expression-results") {
    drawFaces(message.faces);
  } else if (message.type === "stop-detection") {
    lastFaces = [];
    document.getElementById(OVERLAY_ID)?.remove();
  }
  return false;
});
