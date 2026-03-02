export interface ToolCallMeta {
  tool_name: string;
  status: "running" | "success" | "error";
  result_summary: string;
  raw_data?: unknown;
}

export interface DraftNote {
  note_id: string;
  patient_id: string;
  encounter_id: string;
  note_text: string;
  status: "DRAFT" | "APPROVED" | "REJECTED";
  created_at: string;
}

export type ConfidenceLevel = "high" | "low" | "insufficient";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: Date;
  tool_calls?: ToolCallMeta[];
  draft_note?: DraftNote;
  confidence_level?: ConfidenceLevel;
  warning?: string;
  /** True for ephemeral "Searching for the patient..." style messages */
  isToolStatus?: boolean;
}

export interface ChatRequest {
  message: string;
  session_id: string;
}

export interface ChatResponse {
  session_id: string;
  message: string;
  tool_calls: ToolCallMeta[];
  draft_note?: DraftNote;
  confidence_level: ConfidenceLevel;
  warning?: string;
}

export interface NoteApprovalRequest {
  note_id: string;
  approved_text: string;
}

export interface NoteApprovalResponse {
  note_id: string;
  status: string;
  message: string;
}
