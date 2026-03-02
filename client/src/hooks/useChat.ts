import { useCallback, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";
import { apiClient } from "../api/client";
import type { ChatMessage, ToolCallMeta } from "../types";

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [activeToolCalls, setActiveToolCalls] = useState<ToolCallMeta[]>([]);
  const sessionId = useRef<string>(uuidv4());

  // Track the single visible tool-status message for replacement logic
  const currentToolStatusId = useRef<string | null>(null);
  const lastToolStatusTime = useRef<number>(0);
  const pendingToolStatusTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const sendMessage = useCallback(async (content: string) => {
    const trimmed = content.trim();
    if (!trimmed || isLoading) return;

    // Reset tool-status tracking for this request
    currentToolStatusId.current = null;
    lastToolStatusTime.current = 0;
    if (pendingToolStatusTimer.current) {
      clearTimeout(pendingToolStatusTimer.current);
      pendingToolStatusTimer.current = null;
    }

    // Optimistically append the user message
    const userMsg: ChatMessage = {
      id: uuidv4(),
      role: "user",
      content: trimmed,
      timestamp: new Date(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

    // Show a "Reasoning..." spinner while waiting for the first event
    setActiveToolCalls([
      {
        tool_name: "agent",
        status: "running",
        result_summary: "Reasoning...",
      },
    ]);

    try {
      const response = await apiClient.sendMessageStream(
        {
          message: trimmed,
          session_id: sessionId.current,
        },
        // Called each time the agent invokes a tool
        (toolEvent) => {
          // Clear the generic "Reasoning..." indicator once a real tool shows up
          setActiveToolCalls([]);

          const MIN_DISPLAY_MS = 1000;

          const showStatus = (message: string) => {
            const statusId = uuidv4();
            const prevId = currentToolStatusId.current;
            currentToolStatusId.current = statusId;
            lastToolStatusTime.current = Date.now();

            const statusMsg: ChatMessage = {
              id: statusId,
              role: "assistant",
              content: message,
              timestamp: new Date(),
              isToolStatus: true,
            };

            setMessages((prev) => {
              // Remove the previous tool-status message, then append the new one
              const filtered = prevId
                ? prev.filter((m) => m.id !== prevId)
                : prev;
              return [...filtered, statusMsg];
            });
          };

          // Cancel any queued replacement
          if (pendingToolStatusTimer.current) {
            clearTimeout(pendingToolStatusTimer.current);
            pendingToolStatusTimer.current = null;
          }

          const elapsed = Date.now() - lastToolStatusTime.current;

          if (!currentToolStatusId.current || elapsed >= MIN_DISPLAY_MS) {
            // No previous message or it's been showing long enough — replace now
            showStatus(toolEvent.message);
          } else {
            // Queue the replacement after the remaining minimum display time
            const delay = MIN_DISPLAY_MS - elapsed;
            pendingToolStatusTimer.current = setTimeout(() => {
              showStatus(toolEvent.message);
              pendingToolStatusTimer.current = null;
            }, delay);
          }
        }
      );

      // Mark all returned tool calls as success
      const completedToolCalls: ToolCallMeta[] = response.tool_calls.map(
        (tc) => ({ ...tc, status: "success" as const })
      );

      const assistantMsg: ChatMessage = {
        id: uuidv4(),
        role: "assistant",
        content: response.message,
        timestamp: new Date(),
        tool_calls: completedToolCalls,
        draft_note: response.draft_note,
        confidence_level: response.confidence_level,
        warning: response.warning ?? undefined,
      };

      // Remove the tool status message and add the final response
      setMessages((prev) => [
        ...prev.filter((m) => !m.isToolStatus),
        assistantMsg,
      ]);
    } catch {
      const errorMsg: ChatMessage = {
        id: uuidv4(),
        role: "assistant",
        content:
          "An error occurred communicating with the clinical assistant. Please try again.",
        timestamp: new Date(),
        confidence_level: "insufficient",
      };
      // Remove any tool status messages on error too
      setMessages((prev) => [
        ...prev.filter((m) => !m.isToolStatus),
        errorMsg,
      ]);
    } finally {
      setIsLoading(false);
      setActiveToolCalls([]);
      // Clean up any pending timer
      if (pendingToolStatusTimer.current) {
        clearTimeout(pendingToolStatusTimer.current);
        pendingToolStatusTimer.current = null;
      }
      currentToolStatusId.current = null;
    }
  }, [isLoading]);

  const clearHistory = useCallback(() => {
    setMessages([]);
    // Generate a new session ID so server also starts fresh
    sessionId.current = uuidv4();
  }, []);

  return {
    messages,
    isLoading,
    activeToolCalls,
    sendMessage,
    clearHistory,
    sessionId: sessionId.current,
  };
}
