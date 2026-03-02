import { useEffect, useRef } from "react";
import type { ToolCallMeta } from "../types";

interface Props {
  toolCall: ToolCallMeta;
  onClose: () => void;
}

export function ToolCallModal({ toolCall, onClose }: Props) {
  const modalRef = useRef<HTMLDivElement>(null);

  // Close on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  // Close on backdrop click
  const handleBackdropClick = (e: React.MouseEvent) => {
    if (e.target === modalRef.current) {
      onClose();
    }
  };

  const toolNameFormatted = toolCall.tool_name
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());

  return (
    <div
      ref={modalRef}
      className="modal-backdrop"
      onClick={handleBackdropClick}
      role="dialog"
      aria-modal="true"
      aria-labelledby="tool-call-modal-title"
    >
      <div className="modal-content">
        <div className="modal-header">
          <h2 id="tool-call-modal-title" className="modal-title">
            {toolNameFormatted}
          </h2>
          <button
            className="modal-close-btn"
            onClick={onClose}
            aria-label="Close modal"
          >
            ✕
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-section">
            <h3 className="modal-section-title">Status</h3>
            <div className={`modal-status modal-status--${toolCall.status}`}>
              {toolCall.status === "success" && "✓ Success"}
              {toolCall.status === "error" && "✗ Error"}
              {toolCall.status === "running" && "⟳ Running"}
            </div>
          </div>

          <div className="modal-section">
            <h3 className="modal-section-title">Summary</h3>
            <p className="modal-text">{toolCall.result_summary}</p>
          </div>

          {toolCall.raw_data ? (
            <div className="modal-section">
              <h3 className="modal-section-title">Raw Data</h3>
              <pre className="modal-json">
                {JSON.stringify(toolCall.raw_data, null, 2)}
              </pre>
            </div>
          ) : (
            <div className="modal-section">
              <p className="modal-text modal-text--muted">
                No raw data available for this tool call.
              </p>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button className="modal-action-btn" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
