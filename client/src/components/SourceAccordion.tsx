import { useState } from "react";
import type { ToolCallMeta } from "../types";

interface Props {
  toolCalls: ToolCallMeta[];
}

export function SourceAccordion({ toolCalls }: Props) {
  const [open, setOpen] = useState(false);
  const hasData = toolCalls.some((tc) => tc.raw_data);

  if (!hasData) return null;

  return (
    <div className="source-accordion">
      <button
        className="accordion-toggle"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <span className="accordion-chevron">{open ? "▼" : "▶"}</span>
        <span>Show Source Data</span>
      </button>
      {open && (
        <div className="accordion-content" role="region">
          {toolCalls
            .filter((tc) => tc.raw_data)
            .map((tc, i) => (
              <div key={i} className="source-entry">
                <h4 className="source-entry__title">
                  {tc.tool_name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                </h4>
                <pre className="source-entry__json">
                  {JSON.stringify(tc.raw_data, null, 2)}
                </pre>
              </div>
            ))}
        </div>
      )}
    </div>
  );
}
