import { useState } from "react";
import { apiClient } from "../api/client";
import type { DraftNote } from "../types";

export function useNoteApproval() {
  const [approving, setApproving] = useState(false);
  const [approvedNotes, setApprovedNotes] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);

  const approveNote = async (note: DraftNote, editedText: string) => {
    setApproving(true);
    setError(null);
    try {
      await apiClient.approveNote(note.note_id, {
        note_id: note.note_id,
        approved_text: editedText,
      });
      setApprovedNotes((prev) => new Set([...prev, note.note_id]));
    } catch {
      setError("Failed to approve note. Please try again.");
    } finally {
      setApproving(false);
    }
  };

  return { approveNote, approving, approvedNotes, error };
}
