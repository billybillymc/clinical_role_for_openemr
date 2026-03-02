import { useState } from "react";
import { useNoteApproval } from "../hooks/useNoteApproval";
import type { DraftNote } from "../types";

interface Props {
  note: DraftNote;
}

export function DraftNoteCard({ note }: Props) {
  const [editedText, setEditedText] = useState(note.note_text);
  const { approveNote, approving, approvedNotes, error } = useNoteApproval();
  const isApproved = approvedNotes.has(note.note_id);

  if (isApproved) {
    return (
      <div className="draft-note draft-note--approved">
        <span className="draft-note__committed-badge">✓ Committed</span>
        <p>Note <code>{note.note_id}</code> has been committed to the patient record.</p>
      </div>
    );
  }

  return (
    <div className="draft-note">
      <div className="draft-note__header">
        <span className="draft-badge">DRAFT</span>
        <span className="draft-note__id">{note.note_id}</span>
        <span className="draft-note__encounter">Encounter: {note.encounter_id}</span>
      </div>

      <textarea
        className="draft-note__editor"
        value={editedText}
        onChange={(e) => setEditedText(e.target.value)}
        rows={8}
        aria-label="Edit clinical note before approving"
        disabled={approving}
      />

      {error && <p className="draft-note__error">{error}</p>}

      <div className="draft-note__actions">
        <button
          className="btn btn--approve"
          onClick={() => approveNote(note, editedText)}
          disabled={approving || !editedText.trim()}
        >
          {approving ? "Committing..." : "Edit & Approve"}
        </button>
        <p className="draft-note__disclaimer">
          ⚠️ Approving this note will commit it to the patient record. Review carefully.
        </p>
      </div>
    </div>
  );
}
