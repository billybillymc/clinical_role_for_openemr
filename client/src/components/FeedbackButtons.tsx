import { useState } from "react";

interface Props {
  messageId: string;
}

export function FeedbackButtons({ messageId }: Props) {
  const [feedback, setFeedback] = useState<"up" | "down" | null>(null);

  const handleFeedback = (type: "up" | "down") => {
    setFeedback(type);
    // In production: POST /feedback { messageId, type } to LangSmith
    console.debug(`Feedback for ${messageId}: ${type}`);
  };

  return (
    <div className="feedback-buttons" role="group" aria-label="Rate this response">
      <button
        className={`feedback-btn ${feedback === "up" ? "feedback-btn--active" : ""}`}
        onClick={() => handleFeedback("up")}
        aria-label="Helpful"
        title="Helpful"
        disabled={feedback !== null}
      >
        👍
      </button>
      <button
        className={`feedback-btn ${feedback === "down" ? "feedback-btn--active" : ""}`}
        onClick={() => handleFeedback("down")}
        aria-label="Not helpful"
        title="Not helpful"
        disabled={feedback !== null}
      >
        👎
      </button>
      {feedback && (
        <span className="feedback-thanks">Thanks for your feedback</span>
      )}
    </div>
  );
}
