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

function drawLabelStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect): void {
  const color = colorForId(face.id);
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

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

function drawEmojiStyle(ctx: CanvasRenderingContext2D, face: FaceExpression, rect: DOMRect): void {
  // Small badge floating just above the head, not a giant icon covering the face.
  const fontSize = Math.min(40, Math.max(16, rect.width * 0.35));
  const centerX = rect.x + rect.width / 2;
  const centerY = Math.max(fontSize * 0.5, rect.y - fontSize * 0.5);
  ctx.font = `${fontSize}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emojiForExpression(face.label), centerX, centerY);
  ctx.textAlign = "start"; // restore defaults other draw calls this pass rely on
  ctx.textBaseline = "alphabetic";
}

// Dev-mode visualization of MediaPipe's raw FaceDetector output (eyes, nose, mouth,
// ear tragions) — lets you visually confirm what the detector is actually tracking,
// independent of the smoothed box or classifier result.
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

    if (overlayStyle === "emoji") {
      drawEmojiStyle(ctx, face, rect);
    } else {
      drawLabelStyle(ctx, face, rect);
    }

    if (devMode) drawKeypoints(ctx, face);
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
