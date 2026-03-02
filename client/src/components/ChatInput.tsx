import { type KeyboardEvent, useRef, useState } from "react";

interface Props {
  onSend: (message: string) => void;
  disabled: boolean;
}

const PLACEHOLDER = [
  "Find patient Lisa Martinez...",
  "Can she take Aspirin?",
  "What screenings is Thomas Reyes overdue for?",
  "Draft a SOAP note for the last encounter...",
].join("  /  ");

export function ChatInput({ onSend, disabled }: Props) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue("");
    textareaRef.current?.focus();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="chat-input">
      <textarea
        ref={textareaRef}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={disabled ? "Waiting for response..." : PLACEHOLDER}
        disabled={disabled}
        rows={2}
        aria-label="Type a clinical query"
      />
      <button
        className="chat-input__send-btn"
        onClick={handleSend}
        disabled={disabled || !value.trim()}
        aria-label="Send message"
      >
        {disabled ? "..." : "Send"}
      </button>
    </div>
  );
}
