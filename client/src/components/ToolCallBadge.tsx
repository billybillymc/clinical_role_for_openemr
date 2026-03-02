import { useState } from "react";
import type { ToolCallMeta } from "../types";
import { ToolCallModal } from "./ToolCallModal";

interface Props {
  toolCall: ToolCallMeta;
}

const TOOL_ICONS: Record<string, string> = {
  search_patient: "🔍",
  get_clinical_history: "📋",
  check_drug_interactions: "💊",
  draft_clinical_note: "📝",
  analyze_preventive_care_gaps: "🩺",
  agent: "🤖",
};

export function ToolCallBadge({ toolCall }: Props) {
  const [showModal, setShowModal] = useState(false);
  const icon = TOOL_ICONS[toolCall.tool_name] || "⚙️";
  const displayName = toolCall.tool_name.replace(/_/g, " ");

  return (
    <>
      <div className="tool-call-badge">
        <span className="tool-call-badge__icon" aria-hidden="true">
          {icon}
        </span>
        <span className="tool-call-badge__name">{displayName}</span>
        {(toolCall.raw_data || toolCall.result_summary) && (
          <button
            className="tool-call-badge__info-btn"
            onClick={() => setShowModal(true)}
            title="View tool call details"
            aria-label={`View details for ${displayName}`}
          >
            ?
          </button>
        )}
      </div>

      {showModal && (
        <ToolCallModal
          toolCall={toolCall}
          onClose={() => setShowModal(false)}
        />
      )}
    </>
  );
}
