import { describe, expect, it } from "vitest";
import { FaceTracker } from "../src/lib/face-tracker";

function box(x: number, y: number, w = 0.2, h = 0.2) {
  return { x, y, width: w, height: h };
}

describe("FaceTracker", () => {
  it("assigns stable ids with Hungarian optimal matching", () => {
    const tracker = new FaceTracker();
    // Two faces far apart
    const d1 = [
      { box: box(0.1, 0.1), label: "happy", confidence: 0.9, keypoints: [] },
      { box: box(0.6, 0.1), label: "neutral", confidence: 0.9, keypoints: [] },
    ];
    let faces = tracker.update(d1);
    // Need 2 frames to become stable (MIN_STABLE_FRAMES=2)
    faces = tracker.update(d1);
    expect(faces).toHaveLength(2);
    const ids = faces.map((f) => f.id).sort((a, b) => a - b);
    expect(ids[0]).not.toEqual(ids[1]);

    // Swap order of detections — optimal assignment should keep ids stable, not swap
    const d2 = [
      { box: box(0.6, 0.1), label: "neutral", confidence: 0.9, keypoints: [] },
      { box: box(0.1, 0.1), label: "happy", confidence: 0.9, keypoints: [] },
    ];
    faces = tracker.update(d2);
    expect(faces).toHaveLength(2);
    // Find face near 0.1,0.1 should keep original first id
    const leftFace = faces.find((f) => f.box.x < 0.3);
    const rightFace = faces.find((f) => f.box.x > 0.3);
    expect(leftFace?.label).toBe("happy");
    expect(rightFace?.label).toBe("neutral");
  });

  it("keeps track through brief misses (MAX_FRAMES_UNSEEN) but does not display ghost", () => {
    const tracker = new FaceTracker();
    const d = [{ box: box(0.2, 0.2), label: "happy", confidence: 0.8, keypoints: [] }];
    tracker.update(d);
    tracker.update(d);
    let faces = tracker.update(d);
    const firstId = faces[0]!.id;
    // Misses should not display ghost box — immediate disappear
    for (let i = 0; i < 5; i++) {
      faces = tracker.update([]);
      expect(faces).toHaveLength(0);
    }
    // Re-detect near same position should reacquire same id via recentlyLost (within 6 frames + 5s window)
    faces = tracker.update(d);
    faces = tracker.update(d);
    expect(faces[0]!.id).toBe(firstId);
  });

  it("debounces label with hold time", () => {
    const tracker = new FaceTracker();
    const happy = { box: box(0.2, 0.2), label: "happy", confidence: 0.9, keypoints: [] };
    const sad = { box: box(0.2, 0.2), label: "sad", confidence: 0.9, keypoints: [] };
    // Prime with happy for stability
    for (let i = 0; i < 5; i++) tracker.update([happy]);
    let faces = tracker.update([happy]);
    expect(faces[0]!.label).toBe("happy");
    // Single sad should not flip immediately due to majority vote + hold
    faces = tracker.update([sad]);
    // Still happy (majority 5 happy vs 1 sad, plus hold)
    expect(faces[0]!.label).toBe("happy");
  });
});
