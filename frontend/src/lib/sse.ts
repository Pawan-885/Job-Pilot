// Minimal SSE-over-POST client. The browser's EventSource only supports GET without headers, and
// /chat needs a JSON body + Authorization header, so we parse the text/event-stream ourselves.

import { API_URL, auth } from "./api";

export type ChatEvent =
  | { type: "conversation"; id: string }
  | { type: "token"; text: string }
  | { type: "tool_start"; id: string; name: string; args: Record<string, unknown> }
  | { type: "tool_end"; id: string; name: string; result: Record<string, unknown> & { ok: boolean } }
  | { type: "memory"; profile_changed: string[]; facts_added: unknown[]; facts_superseded: number[] }
  | { type: "error"; message: string }
  | {
      type: "done";
      message_id: number | null;
      conversation_id: string;
      latency_ms: number;
      usage: { llm_calls: number; prompt_tokens: number; completion_tokens: number; cost_usd: number };
      tool_calls: string[];
      final_text: string;
    };

export async function streamChat(
  message: string,
  conversationId: string | null,
  onEvent: (e: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${auth.token() ?? ""}` },
    body: JSON.stringify({ message, conversation_id: conversationId }),
    signal,
  });
  if (res.status === 401) {
    auth.clear();
    window.location.href = "/login";
    return;
  }
  if (res.status === 429) {
    onEvent({ type: "error", message: "You're sending messages too fast — wait a moment and try again." });
    return;
  }
  if (!res.ok || !res.body) {
    onEvent({ type: "error", message: `Request failed (${res.status}).` });
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    // Events are separated by a blank line; sse-starlette uses \r\n.
    const parts = buf.split(/\r?\n\r?\n/);
    buf = parts.pop() ?? "";
    for (const part of parts) {
      const data = part
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (!data) continue; // comments / pings
      try {
        onEvent(JSON.parse(data) as ChatEvent);
      } catch {
        /* ignore malformed chunk */
      }
    }
  }
}
