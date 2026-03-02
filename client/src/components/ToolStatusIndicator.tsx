import type { ToolCallMeta } from "../types";

const TOOL_LABELS: Record<string, string> = {
  search_patient: "Searching patient records",
  get_clinical_history: "Retrieving clinical history",
  check_drug_interactions: "Checking drug interactions",
  draft_clinical_note: "Preparing draft note",
  analyze_preventive_care_gaps: "Analyzing preventive care gaps",
  get_dosage_guidelines: "Looking up dosage guidelines",
  analyze_preventive_care: "Analyzing preventive care",
  search_clinical_trials: "Searching clinical trials",
  check_drug_shortage: "Checking drug supply",
  check_drug_recalls: "Checking drug recalls",
  biosphere_threat_scanner: "Scanning environmental threats",
  agent: "Reasoning",
};

interface Props {
  toolCalls: ToolCallMeta[];
}

export function ToolStatusIndicator({ toolCalls }: Props) {
  if (!toolCalls.length) return null;

  return (
    <div className="tool-status-container">
      {toolCalls.map((tc, i) => (
        <div key={i} className={`tool-status tool-status--${tc.status}`}>
          {tc.status === "running" && <span className="spinner" aria-hidden="true" />}
          {tc.status === "success" && <span className="status-icon status-icon--success">✓</span>}
          {tc.status === "error" && <span className="status-icon status-icon--error">✗</span>}
          <span className="tool-status__label">
            {TOOL_LABELS[tc.tool_name] ?? tc.tool_name.replace(/_/g, " ")}
            {tc.status === "running" ? "..." : ""}
          </span>
        </div>
      ))}
    </div>
  );
}
