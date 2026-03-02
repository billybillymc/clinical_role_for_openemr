import { useEffect, useState } from "react";
import type { ChatMessage } from "../types";
import { DraftNoteCard } from "./DraftNoteCard";
import { FeedbackButtons } from "./FeedbackButtons";
import { SourceAccordion } from "./SourceAccordion";
import { ToolCallDisplay } from "./ToolCallDisplay";

interface Props {
  message: ChatMessage;
}

function ConfidenceWarning({ warning }: { warning: string }) {
  return (
    <div className="confidence-warning" role="alert">
      <span className="confidence-warning__icon">⚠️</span>
      <span>{warning}</span>
    </div>
  );
}

function formatTime(date: Date): string {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

/** Compact tool-status bubble that cycles through stages:
 *  0-2 s: original text
 *  2-4 s: "Still {text}..."
 *  4 s+:  "Reasoning about {last word}..." */
function ToolStatusBubble({ text }: { text: string }) {
  const [stage, setStage] = useState<0 | 1 | 2>(0);

  useEffect(() => {
    const t1 = setTimeout(() => setStage(1), 2000);
    const t2 = setTimeout(() => setStage(2), 4000);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, []);

  let displayText: string;
  if (stage === 0) {
    displayText = text;
  } else if (stage === 1) {
    displayText = `Still ${text.charAt(0).toLowerCase()}${text.slice(1)}`;
  } else {
    const lastWord = text.trim().split(/\s+/).pop() ?? text;
    displayText = `Reasoning about ${lastWord.toLowerCase().replace(/\.+$/, "")}...`;
  }

  return (
    <div className={`message-bubble message-bubble--tool-status${stage > 0 ? " message-bubble--tool-status-stale" : ""}`}>
      <span className="spinner" aria-hidden="true" />
      <span className="message-bubble__status-text">{displayText}</span>
    </div>
  );
}

export function MessageBubble({ message }: Props) {
  const isUser = message.role === "user";

  if (message.isToolStatus) {
    return <ToolStatusBubble text={message.content} />;
  }

  return (
    <div
      className={`message-bubble message-bubble--${message.role}`}
      data-confidence={message.confidence_level}
    >
      {message.warning && <ConfidenceWarning warning={message.warning} />}

      <div className="message-bubble__content">
        <p className="message-bubble__text">{message.content}</p>
      </div>

      {message.tool_calls && message.tool_calls.length > 0 && (
        <ToolCallDisplay toolCalls={message.tool_calls} />
      )}

      {message.tool_calls && message.tool_calls.length > 0 && (
        <SourceAccordion toolCalls={message.tool_calls} />
      )}

      {message.draft_note && <DraftNoteCard note={message.draft_note} />}

      <div className="message-bubble__footer">
        <time className="message-bubble__time" dateTime={message.timestamp.toISOString()}>
          {formatTime(message.timestamp)}
        </time>
        {!isUser && <FeedbackButtons messageId={message.id} />}
      </div>
    </div>
  );
}
