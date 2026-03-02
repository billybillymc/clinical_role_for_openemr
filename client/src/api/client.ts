import axios from "axios";
import type {
  ChatRequest,
  ChatResponse,
  NoteApprovalRequest,
  NoteApprovalResponse,
} from "../types";

const BASE_URL =
  (import.meta as unknown as { env: { VITE_API_BASE_URL?: string } }).env
    .VITE_API_BASE_URL ?? "/api/v1";

function getAccessToken(): string | null {
  try {
    const stored = sessionStorage.getItem("auth");
    if (stored) {
      const parsed = JSON.parse(stored);
      return parsed.accessToken ?? null;
    }
  } catch {
    // ignore
  }
  return null;
}

const http = axios.create({
  baseURL: BASE_URL,
  headers: { "Content-Type": "application/json" },
});

// Attach auth token to every request
http.interceptors.request.use((config) => {
  const token = getAccessToken();
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// On 401, redirect to login
http.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      sessionStorage.removeItem("auth");
      window.location.href = "/login";
    }
    return Promise.reject(err);
  }
);

/** SSE event from the /chat/stream endpoint */
export interface SSEToolStatusEvent {
  tool_name: string;
  message: string;
}

export const apiClient = {
  sendMessage: async (payload: ChatRequest): Promise<ChatResponse> => {
    const { data } = await http.post<ChatResponse>("/chat", payload);
    return data;
  },

  /**
   * Stream chat via SSE. Calls `onToolStatus` for each tool the agent invokes,
   * then resolves the promise with the final ChatResponse.
   */
  sendMessageStream: async (
    payload: ChatRequest,
    onToolStatus: (event: SSEToolStatusEvent) => void
  ): Promise<ChatResponse> => {
    const token = getAccessToken();
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }

    const res = await fetch(`${BASE_URL}/chat/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });

    if (res.status === 401) {
      sessionStorage.removeItem("auth");
      window.location.href = "/login";
      throw new Error("Unauthorized");
    }

    if (!res.ok) {
      throw new Error(`Stream request failed: ${res.status}`);
    }

    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResponse: ChatResponse | null = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Parse SSE events from buffer (event: <type>\ndata: <json>\n\n)
      const parts = buffer.split("\n\n");
      // Keep the last incomplete part in the buffer
      buffer = parts.pop() ?? "";

      for (const part of parts) {
        const trimmed = part.trim();
        if (!trimmed) continue;

        let eventType = "message";
        let dataStr = "";

        for (const line of trimmed.split("\n")) {
          if (line.startsWith("event: ")) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith("data: ")) {
            dataStr = line.slice(6);
          }
        }

        if (!dataStr) continue;

        try {
          const parsed = JSON.parse(dataStr);
          if (eventType === "tool_status") {
            onToolStatus(parsed as SSEToolStatusEvent);
          } else if (eventType === "response") {
            finalResponse = parsed as ChatResponse;
          }
        } catch {
          // skip malformed events
        }
      }
    }

    if (!finalResponse) {
      throw new Error("Stream ended without a response event");
    }
    return finalResponse;
  },

  approveNote: async (
    noteId: string,
    payload: NoteApprovalRequest
  ): Promise<NoteApprovalResponse> => {
    const { data } = await http.post<NoteApprovalResponse>(
      `/notes/${noteId}/approve`,
      payload
    );
    return data;
  },

  getSessionHistory: async (sessionId: string) => {
    const { data } = await http.get(`/sessions/${sessionId}/history`);
    return data;
  },

  healthCheck: async (): Promise<{ status: string }> => {
    const { data } = await http.get<{ status: string }>("/health");
    return data;
  },
};
