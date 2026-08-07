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
  // The label actually shown to the user — decoupled from the raw majority vote so it
  // can be held steady for LABEL_HOLD_MS even while the majority itself flips around.
  displayedLabel: string;
  displayedLabelChangedAt: number;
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
// Raised from 3 — with a single flaky BlazeFace miss every few ticks (a known issue,
// see MIN_DETECTION_CONFIDENCE tuning in offscreen/index.ts), 3 misses (~0.6s at the
// normal tick rate) was enough to drop a still-present face's track and re-spawn it
// under a brand new id on the very next frame. This was the direct cause of a single
// on-screen person accumulating speaker ids #1, #2, #3... in a single session.
const MAX_FRAMES_UNSEEN = 15;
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

export class FaceTracker {
  private tracks: Track[] = [];
  private recentlyLost: LostTrack[] = [];
  private nextId = 1;

  update(detections: RawDetection[]): TrackedFace[] {
    const now = Date.now();
    const unmatched = new Set(detections.map((_, i) => i));
    const nextTracks: Track[] = [];

    // Drop expired entries from the reacquisition buffer up front.
    this.recentlyLost = this.recentlyLost.filter((lost) => now - lost.lostAt <= REACQUIRE_WINDOW_MS);

    // Greedy nearest-IoU matching, processed in descending track-box size so the
    // largest (usually closest/most confident) faces claim their best match first
    // when two faces' boxes both overlap the same detection.
    const orderedTracks = [...this.tracks].sort(
      (a, b) => b.box.width * b.box.height - a.box.width * a.box.height,
    );

    for (const track of orderedTracks) {
      let bestIdx = -1;
      let bestIou = IOU_MATCH_THRESHOLD;
      for (const i of unmatched) {
        const detection = detections[i];
        if (!detection) continue;
        const score = iou(track.box, detection.box);
        if (score > bestIou) {
          bestIou = score;
          bestIdx = i;
        }
      }

      if (bestIdx === -1) {
        if (track.framesSinceSeen + 1 <= MAX_FRAMES_UNSEEN) {
          nextTracks.push({ ...track, framesSinceSeen: track.framesSinceSeen + 1 });
        } else {
          this.recentlyLost.push({ track, lostAt: now });
        }
        continue;
      }

      const detection = detections[bestIdx];
      if (!detection) continue;
      unmatched.delete(bestIdx);

      const labelHistory = [detection.label, ...track.labelHistory].slice(0, LABEL_HISTORY);
      const majority = majorityLabel(labelHistory);
      const canChange = now - track.displayedLabelChangedAt >= LABEL_HOLD_MS;
      const displayedLabel = majority !== track.displayedLabel && canChange ? majority : track.displayedLabel;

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
      });
    }

    for (const i of unmatched) {
      const detection = detections[i];
      if (!detection) continue;

      // Before minting a new id, check whether this detection is close to where a
      // recently-dropped track was last seen — likely the same face reappearing after
      // a longer gap than MAX_FRAMES_UNSEEN covers (e.g. a run of missed detections),
      // not a genuinely new person.
      const detectionCenter = center(detection.box);
      let reacquired: LostTrack | null = null;
      let bestDistance = REACQUIRE_MAX_CENTER_DISTANCE;
      for (const lost of this.recentlyLost) {
        const d = distance(detectionCenter, center(lost.track.box));
        if (d < bestDistance) {
          bestDistance = d;
          reacquired = lost;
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
      });
    }

    this.tracks = nextTracks;

    // Emit every surviving track, not just ones matched this exact frame — FaceDetector
    // occasionally misses a real face for a single frame, and without this a track would
    // flicker off and back on every time that happens instead of holding its last position.
    return this.tracks.filter((track) => track.consecutiveSeen >= MIN_STABLE_FRAMES).map((track) => ({
      id: track.id,
      box: track.box,
      label: track.displayedLabel,
      confidence: track.lastConfidence,
      keypoints: track.lastKeypoints,
    }));
  }
}
