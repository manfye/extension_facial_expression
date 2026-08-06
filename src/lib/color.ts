// Stable color for a numeric id (FaceTracker track id / speakerId), shared by the
// content script overlay and the history page so the same id reads as the same color
// in both places. Golden-angle hue spacing keeps adjacent ids visually distinct.
export function colorForId(id: number): string {
  const hue = (id * 137.508) % 360;
  return `hsl(${hue}, 85%, 55%)`;
}
