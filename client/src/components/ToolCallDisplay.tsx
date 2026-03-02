import { useState } from "react";
import type { ToolCallMeta } from "../types";
import { ToolCallModal } from "./ToolCallModal";

interface Props {
  toolCalls: ToolCallMeta[];
}

const TOOL_ICONS: Record<string, string> = {
  search_patient: "🔍",
  get_clinical_history: "📋",
  get_lab_results: "🧪",
  check_drug_interactions: "💊",
  check_general_drug_interaction: "💊",
  check_drug_interactions_hybrid: "💊",
  draft_clinical_note: "📝",
  analyze_preventive_care_gaps: "🩺",
  get_dosage_guidelines_openfda: "💉",
  recall_memory: "🧠",
  save_memory: "💾",
  use_specialty_tool: "🔧",
  get_dosage_guidelines: "💉",
  analyze_preventive_care: "🩺",
  biosphere_threat_scanner: "🌍",
  search_clinical_trials: "🔬",
  check_drug_shortage: "📦",
  check_drug_recalls: "⚠️",
  query_openfda: "🏛️",
  query_rxnav: "💉",
};

const TOOL_LABELS: Record<string, string> = {
  search_patient: "Search Patient",
  get_clinical_history: "Clinical History",
  get_lab_results: "Lab Results",
  check_drug_interactions: "Drug Interactions",
  check_general_drug_interaction: "Drug Interactions",
  check_drug_interactions_hybrid: "Drug Interactions",
  draft_clinical_note: "Draft Note",
  analyze_preventive_care_gaps: "Preventive Care",
  get_dosage_guidelines_openfda: "Dosage Guidelines",
  recall_memory: "Recall Memory",
  save_memory: "Save Memory",
  use_specialty_tool: "Specialty Tool",
  get_dosage_guidelines: "Dosage Guidelines",
  analyze_preventive_care: "Preventive Care",
  biosphere_threat_scanner: "Environmental Scan",
  search_clinical_trials: "Clinical Trials",
  check_drug_shortage: "Drug Shortage",
  check_drug_recalls: "Drug Recalls",
  query_openfda: "OpenFDA",
  query_rxnav: "RxNav",
};

export function ToolCallDisplay({ toolCalls }: Props) {
  const [selectedToolCall, setSelectedToolCall] = useState<ToolCallMeta | null>(null);

  if (!toolCalls || toolCalls.length === 0) {
    return null;
  }

  return (
    <>
      <div className="tool-call-display">
        <div className="tool-call-display__label">Tools used:</div>
        <div className="tool-call-display__items">
          {toolCalls.map((tc, i) => (
            <div key={i} className="tool-call-item">
              <span className="tool-call-item__icon" title={TOOL_LABELS[tc.tool_name] || tc.tool_name}>
                {TOOL_ICONS[tc.tool_name] || "🔧"}
              </span>
              <span className="tool-call-item__name">
                {TOOL_LABELS[tc.tool_name] || tc.tool_name.replace(/_/g, " ")}
              </span>
              <button
                className="tool-call-item__info-btn"
                onClick={() => setSelectedToolCall(tc)}
                title="View tool call details"
                aria-label={`View details for ${tc.tool_name}`}
              >
                ?
              </button>
            </div>
          ))}
        </div>
      </div>

      {selectedToolCall && (
        <ToolCallModal
          toolCall={selectedToolCall}
          onClose={() => setSelectedToolCall(null)}
        />
      )}
    </>
  );
}
