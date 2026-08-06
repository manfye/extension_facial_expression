// Must cover every label expression-model.ts can emit (see LABELS there).
export const EXPRESSION_EMOJI: Record<string, string> = {
  angry: "😠",
  disgust: "🤢",
  fearful: "😨",
  happy: "😄",
  neutral: "😐",
  sad: "😢",
  surprised: "😲",
  uncertain: "❓",
};

export function emojiForExpression(label: string): string {
  return EXPRESSION_EMOJI[label] ?? "❓";
}
