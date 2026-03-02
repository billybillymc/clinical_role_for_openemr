import { useEffect, useRef } from "react";
import type { ChatMessage, ToolCallMeta } from "../types";
import { MessageBubble } from "./MessageBubble";
import { ToolStatusIndicator } from "./ToolStatusIndicator";

interface Props {
  messages: ChatMessage[];
  isLoading: boolean;
  activeToolCalls: ToolCallMeta[];
}

export function ChatWindow({ messages, isLoading, activeToolCalls }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <div className="chat-window" role="log" aria-live="polite" aria-label="Chat messages">
      {messages.length === 0 && (
        <div className="chat-window__empty">
          <p>Welcome to the Clinical Role.</p>
          <p>Try: <em>"Find patient Lisa Martinez"</em></p>
        </div>
      )}

      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}

      {isLoading && (
        <div className="thinking-indicator">
          <ToolStatusIndicator toolCalls={activeToolCalls} />
        </div>
      )}

      <div ref={bottomRef} aria-hidden="true" />
    </div>
  );
}
