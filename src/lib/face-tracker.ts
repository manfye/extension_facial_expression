// Frame-to-frame stabilization for face detections. FaceDetector + the expression
// classifier run independently on every frame with no notion of identity, so raw
// output jitters (box edges wobble a few px, label flips between two close calls).
// This matches detections to previous-frame tracks by IoU, smooths the box with an
// EMA, and debounces the label with a majority vote over recent frames plus a
// minimum on-screen hold time.
//
// Each track also gets a stable numeric id for as long as it stays matched, so a
// multi-face overlay can render a consistent color/style per face across frames
// instead of colors reassigning arbitrarily every tick.

interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Point {
  x: number;
  y: number;
}

export interface RawDetection {
  box: Box;
  label: string;
  confidence: number;
  keypoints: Point[];
  embedding?: Float32Array;
  logits?: Float32Array; // raw 7 logits from MobileFaceNet, for temporal sliding window
}

export interface TrackedFace {
  id: number;
  box: Box;
  label: string;
  confidence: number;
  keypoints: Point[];
}

interface Track {
  id: number;
  consecutiveSeen: number;
  box: Box; // EMA-smoothed
  labelHistory: string[]; // most recent first, capped at LABEL_HISTORY
  framesSinceSeen: number;
  lastConfidence: number;
  lastKeypoints: Point[];
  displayedLabel: string;
  displayedLabelChangedAt: number;
  pendingLabel: string;
  pendingCount: number;
  lastEmbedding?: Float32Array;
}

interface LostTrack {
  track: Track;
  lostAt: number;
}

const IOU_MATCH_THRESHOLD = 0.3;
// lerp(oldBox, newDetection, BOX_SMOOTHING) — 0 = frozen (ignores new detections
// entirely, max smoothing), 1 = raw passthrough (no smoothing, full per-frame jitter).
// (The previous comment here had this backwards.) Lowered from 0.5 to 0.3 — per-frame
// detector jitter was still visibly shaking the box even with smoothing "on".
const BOX_SMOOTHING = 0.3;
// Raised from 5 — the expression classifier's confidence is often low/noisy per frame
// (see the known crop-alignment accuracy gap in expression-model.ts), so a short
// majority-vote window still let the displayed label flicker between two close calls.
const LABEL_HISTORY = 9;
// Keep a bit of grace for a single missed detector tick (~1s), but don't linger
// on-screen when the person actually left — display is gated to framesSinceSeen===0
// below, so longer grace only helps reacquire the same id without showing a ghost box.
const MAX_FRAMES_UNSEEN = 6;
// Even with the grace period above, a track can still lapse for longer than that (e.g.
// the face briefly leaves frame, or a long run of misses in a row). Rather than let a
// re-detected face spawn a new id outright, unmatched detections first get a chance to
// reacquire a recently-dropped track's id by proximity — see REACQUIRE_* below.
const REACQUIRE_WINDOW_MS = 5000;
const REACQUIRE_MAX_CENTER_DISTANCE = 0.25; // normalized [0,1] frame units
// Even with the majority vote above, a genuinely noisy classifier can still flip the
// majority every tick. This puts a hard floor under how often the *displayed* label
// can change, independent of how noisy the underlying per-frame classification is.
const LABEL_HOLD_MS = 1200;
const MIN_STABLE_FRAMES = 2;

function center(box: Box): Point {
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) dot += (a[i] ?? 0) * (b[i] ?? 0);
  return dot;
}

function iou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);

  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function majorityLabel(history: string[]): string {
  const counts = new Map<string, number>();
  let best = history[0] ?? "neutral";
  let bestCount = 0;
  for (const label of history) {
    const count = (counts.get(label) ?? 0) + 1;
    counts.set(label, count);
    if (count > bestCount) {
      bestCount = count;
      best = label;
    }
  }
  return best;
}

function findOptimalAssignment(tracks: Track[], detections: RawDetection[]): Map<number, number> {
  const n = tracks.length;
  const m = detections.length;
  let bestScore = -1;
  let bestMatches = -1;
  let bestAssign = new Map<number, number>();
  const used = new Array<boolean>(m).fill(false);
  const current = new Map<number, number>();

  function dfs(idx: number, score: number): void {
    if (idx >= n) {
      const matches = current.size;
      if (score > bestScore || (score === bestScore && matches > bestMatches)) {
        bestScore = score;
        bestMatches = matches;
        bestAssign = new Map(current);
      }
      return;
    }
    // Leave unmatched
    dfs(idx + 1, score);
    // Try each detection
    for (let j = 0; j < m; j++) {
      if (used[j]) continue;
      const d = detections[j];
      const t = tracks[idx];
      if (!d || !t) continue;
      const s = iou(t.box, d.box);
      if (s < IOU_MATCH_THRESHOLD) continue;
      used[j] = true;
      current.set(idx, j);
      dfs(idx + 1, score + s);
      current.delete(idx);
      used[j] = false;
    }
  }

  dfs(0, 0);
  return bestAssign;
}

export class FaceTracker {
  private tracks: Track[] = [];
  private recentlyLost: LostTrack[] = [];
  private nextId = 1;

  get hasRecentlyLost(): boolean {
    return this.recentlyLost.length > 0;
  }

  update(detections: RawDetection[]): TrackedFace[] {
    const now = Date.now();
    const nextTracks: Track[] = [];

    // Drop expired entries from the reacquisition buffer up front.
    this.recentlyLost = this.recentlyLost.filter((lost) => now - lost.lostAt <= REACQUIRE_WINDOW_MS);

    const assignment = findOptimalAssignment(this.tracks, detections);
    const matchedDetections = new Set<number>(assignment.values());

    for (let tIdx = 0; tIdx < this.tracks.length; tIdx++) {
      const track = this.tracks[tIdx];
      if (!track) continue;
      const dIdx = assignment.get(tIdx);
      if (dIdx === undefined) {
        if (track.framesSinceSeen + 1 <= MAX_FRAMES_UNSEEN) {
          nextTracks.push({ ...track, framesSinceSeen: track.framesSinceSeen + 1 });
        } else {
          this.recentlyLost.push({ track, lostAt: now });
        }
        continue;
      }

      const detection = detections[dIdx];
      if (!detection) continue;

      const labelHistory = [detection.label, ...track.labelHistory].slice(0, LABEL_HISTORY);
      const majority = majorityLabel(labelHistory);
      // Require 2 consecutive ticks of the new majority to avoid 1-2 frame flicker
      let pendingLabel = track.pendingLabel;
      let pendingCount = track.pendingCount;
      if (majority === pendingLabel) {
        pendingCount += 1;
      } else {
        pendingLabel = majority;
        pendingCount = 1;
      }
      const canChange = now - track.displayedLabelChangedAt >= LABEL_HOLD_MS;
      const stableForTwo = pendingCount >= 2;
      // If majority already equals displayed, reset pending
      if (majority === track.displayedLabel) {
        pendingLabel = majority;
        pendingCount = 0;
      }
      const shouldChange = majority !== track.displayedLabel && canChange && stableForTwo;
      const displayedLabel = shouldChange ? majority : track.displayedLabel;
      const finalPendingLabel = shouldChange ? majority : pendingLabel;
      const finalPendingCount = shouldChange ? 0 : pendingCount;

      nextTracks.push({
        id: track.id,
        consecutiveSeen: track.consecutiveSeen + 1,
        box: {
          x: lerp(track.box.x, detection.box.x, BOX_SMOOTHING),
          y: lerp(track.box.y, detection.box.y, BOX_SMOOTHING),
          width: lerp(track.box.width, detection.box.width, BOX_SMOOTHING),
          height: lerp(track.box.height, detection.box.height, BOX_SMOOTHING),
        },
        labelHistory,
        framesSinceSeen: 0,
        lastConfidence: detection.confidence,
        lastKeypoints: detection.keypoints,
        displayedLabel,
        displayedLabelChangedAt: displayedLabel === track.displayedLabel ? track.displayedLabelChangedAt : now,
        pendingLabel: finalPendingLabel,
        pendingCount: finalPendingCount,
        lastEmbedding: detection.embedding ?? track.lastEmbedding,
      });
    }

    for (let dIdx = 0; dIdx < detections.length; dIdx++) {
      if (matchedDetections.has(dIdx)) continue;
      const detection = detections[dIdx];
      if (!detection) continue;

      // Before minting a new id, check whether this detection is close to where a
      // recently-dropped track was last seen — likely the same face reappearing after
      // a longer gap than MAX_FRAMES_UNSEEN covers (e.g. a run of missed detections),
      // not a genuinely new person.
      const detectionCenter = center(detection.box);
      let reacquired: LostTrack | null = null;
      // Prefer embedding cosine when available (on-demand SFace), fallback to center distance
      if (detection.embedding) {
        let bestCosine = 0.5; // SFace threshold
        for (const lost of this.recentlyLost) {
          const emb = lost.track.lastEmbedding;
          if (!emb) continue;
          const c = cosineSimilarity(detection.embedding, emb);
          if (c > bestCosine) {
            bestCosine = c;
            reacquired = lost;
          }
        }
      }
      if (!reacquired) {
        let bestDistance = REACQUIRE_MAX_CENTER_DISTANCE;
        for (const lost of this.recentlyLost) {
          const d = distance(detectionCenter, center(lost.track.box));
          if (d < bestDistance) {
            bestDistance = d;
            reacquired = lost;
          }
        }
      }
      if (reacquired) {
        this.recentlyLost = this.recentlyLost.filter((lost) => lost !== reacquired);
      }

      nextTracks.push({
        id: reacquired?.track.id ?? this.nextId++,
        consecutiveSeen: 1,
        box: detection.box,
        labelHistory: [detection.label],
        framesSinceSeen: 0,
        lastConfidence: detection.confidence,
        lastKeypoints: detection.keypoints,
        displayedLabel: detection.label,
        displayedLabelChangedAt: now,
        pendingLabel: detection.label,
        pendingCount: 0,
        lastEmbedding: detection.embedding ?? reacquired?.track.lastEmbedding,
      });
    }

    this.tracks = nextTracks;

    // Only emit tracks that were matched this frame — so the box disappears immediately
    // when the face leaves, instead of lingering as a ghost for MAX_FRAMES_UNSEEN.
    // A single missed tick is tolerated via the reacquire buffer above, not by holding
    // the ghost on-screen.
    return this.tracks.filter((track) => track.consecutiveSeen >= MIN_STABLE_FRAMES && track.framesSinceSeen === 0).map((track) => ({
      id: track.id,
      box: track.box,
      label: track.displayedLabel,
      confidence: track.lastConfidence,
      keypoints: track.lastKeypoints,
    }));
  }
}
