"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { AlertCircle, ArrowUp, Brain, Loader2, MessageSquarePlus, Search, Sparkles, Trash2, Wrench } from "lucide-react";
import { endpoints, type Conversation, type Job, type Memory, type StoredMessage } from "@/lib/api";
import { streamChat, type ChatEvent } from "@/lib/sse";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/input";
import { JobCard } from "@/components/job-card";
import { ProfilePanel } from "@/components/profile-panel";

type ToolRun = { id: string; name: string; status: "running" | "done" | "error" };
type Item = {
  key: string;
  role: "user" | "assistant";
  text: string;
  jobs: Job[];
  tools: ToolRun[];
  error?: string;
  latencyMs?: number;
  streaming?: boolean;
};

const TOOL_LABEL: Record<string, string> = {
  search_jobs: "Searching jobs",
  recommend_jobs: "Ranking jobs for you",
  get_job_details: "Reading the posting",
  compare_jobs: "Comparing jobs",
  update_profile: "Updating your profile",
  remember_fact: "Remembering that",
  recall_memory: "Checking my notes",
  save_job: "Saving job",
  dismiss_job: "Noting your feedback",
};

const SUGGESTIONS = [
  "I'm a new grad, good at Python and SQL, looking for data analyst roles",
  "Find remote backend jobs with Python, at least $120k",
  "What would you recommend for me?",
];

function jobsFromResult(result: Record<string, unknown>): Job[] {
  const jobs = result?.jobs;
  return Array.isArray(jobs) ? (jobs as Job[]).filter((j) => typeof j?.id === "number") : [];
}

function mergeJobs(a: Job[], b: Job[]): Job[] {
  const seen = new Set(a.map((j) => j.id));
  return [...a, ...b.filter((j) => !seen.has(j.id))];
}

/** Rebuild UI items from stored messages (user / assistant / tool rows). */
function itemsFromHistory(msgs: StoredMessage[]): Item[] {
  const out: Item[] = [];
  let cur: Item | null = null;
  for (const m of msgs) {
    if (m.role === "user") {
      out.push({ key: `u${m.id}`, role: "user", text: m.content, jobs: [], tools: [] });
      cur = null;
      continue;
    }
    if (!cur) {
      cur = { key: `a${m.id}`, role: "assistant", text: "", jobs: [], tools: [] };
      out.push(cur);
    }
    if (m.role === "tool") {
      try {
        cur.jobs = mergeJobs(cur.jobs, jobsFromResult(JSON.parse(m.content)));
      } catch {}
    } else if (m.content) {
      cur.text = cur.text ? `${cur.text}\n\n${m.content}` : m.content;
    }
  }
  return out;
}

export function ChatView() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [memory, setMemory] = useState<Memory | null>(null);
  const [memoryPulse, setMemoryPulse] = useState(false);
  const [showProfile, setShowProfile] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshMemory = useCallback(async () => {
    setMemory(await endpoints.memory());
  }, []);
  const refreshConversations = useCallback(async () => {
    setConversations(await endpoints.conversations());
  }, []);

  useEffect(() => {
    refreshMemory().catch(() => {});
    refreshConversations().catch(() => {});
  }, [refreshMemory, refreshConversations]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [items]);

  async function openConversation(id: string) {
    abortRef.current?.abort();
    setConversationId(id);
    setItems(itemsFromHistory(await endpoints.messages(id)));
  }

  function newChat() {
    abortRef.current?.abort();
    setConversationId(null);
    setItems([]);
  }

  const updateLast = (fn: (it: Item) => Item) =>
    setItems((prev) => (prev.length ? [...prev.slice(0, -1), fn(prev[prev.length - 1])] : prev));

  async function send(text: string) {
    const msg = text.trim();
    if (!msg || busy) return;
    setInput("");
    setBusy(true);
    const now = Date.now();
    setItems((prev) => [
      ...prev,
      { key: `u${now}`, role: "user", text: msg, jobs: [], tools: [] },
      { key: `a${now}`, role: "assistant", text: "", jobs: [], tools: [], streaming: true },
    ]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      await streamChat(
        msg,
        conversationId,
        (e: ChatEvent) => {
          switch (e.type) {
            case "conversation":
              setConversationId(e.id);
              break;
            case "token":
              updateLast((it) => ({ ...it, text: it.text + e.text }));
              break;
            case "tool_start":
              // A new tool round means the text so far was a preamble; keep it.
              updateLast((it) => ({ ...it, tools: [...it.tools, { id: e.id, name: e.name, status: "running" }] }));
              break;
            case "tool_end":
              updateLast((it) => ({
                ...it,
                jobs: mergeJobs(it.jobs, jobsFromResult(e.result)),
                tools: it.tools.map((t) => (t.id === e.id ? { ...t, status: e.result.ok ? "done" : "error" } : t)),
              }));
              if (["save_job", "dismiss_job", "update_profile", "remember_fact"].includes(e.name)) {
                refreshMemory().catch(() => {});
              }
              break;
            case "memory":
              setMemoryPulse(true);
              setTimeout(() => setMemoryPulse(false), 2500);
              refreshMemory().catch(() => {});
              break;
            case "error":
              updateLast((it) => ({ ...it, error: e.message }));
              break;
            case "done":
              updateLast((it) => ({ ...it, streaming: false, latencyMs: e.latency_ms }));
              break;
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        updateLast((it) => ({ ...it, error: "Connection lost. Please try again." }));
      }
    } finally {
      updateLast((it) => ({ ...it, streaming: false }));
      setBusy(false);
      refreshConversations().catch(() => {});
    }
  }

  return (
    <div className="flex h-[calc(100vh-3.5rem)]">
      {/* conversations */}
      <aside className="hidden w-60 shrink-0 flex-col border-r md:flex">
        <div className="p-3">
          <Button variant="outline" className="w-full justify-start" onClick={newChat}>
            <MessageSquarePlus className="h-4 w-4" /> New chat
          </Button>
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-3">
          {conversations.map((c) => (
            <div
              key={c.id}
              className={cn(
                "group flex items-center rounded-md text-sm hover:bg-accent",
                c.id === conversationId && "bg-accent",
              )}
            >
              <button className="min-w-0 flex-1 truncate px-2 py-1.5 text-left" onClick={() => openConversation(c.id)}>
                {c.title ?? "Untitled"}
              </button>
              <button
                className="mr-1 opacity-0 group-hover:opacity-100"
                aria-label="Delete conversation"
                onClick={async () => {
                  await endpoints.deleteConversation(c.id);
                  if (c.id === conversationId) newChat();
                  refreshConversations();
                }}
              >
                <Trash2 className="h-3.5 w-3.5 text-muted-foreground hover:text-destructive" />
              </button>
            </div>
          ))}
        </nav>
      </aside>

      {/* chat */}
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
            {items.length === 0 && (
              <div className="pt-16 text-center">
                <Sparkles className="mx-auto h-8 w-8 text-primary" />
                <h1 className="mt-3 text-2xl font-semibold">What kind of job are you looking for?</h1>
                <p className="mt-1 text-sm text-muted-foreground">
                  Tell me about yourself in plain words. I&apos;ll search ~20k live US postings and remember what you like.
                </p>
                <div className="mt-6 grid gap-2">
                  {SUGGESTIONS.map((s) => (
                    <button
                      key={s}
                      className="rounded-lg border px-4 py-2.5 text-left text-sm hover:bg-accent"
                      onClick={() => send(s)}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {items.map((it) =>
              it.role === "user" ? (
                <div key={it.key} className="flex justify-end">
                  <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-primary px-4 py-2 text-sm text-primary-foreground">
                    {it.text}
                  </div>
                </div>
              ) : (
                <div key={it.key} className="space-y-3">
                  {it.tools.length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {it.tools.map((t) => (
                        <span
                          key={t.id}
                          className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs text-muted-foreground"
                        >
                          {t.status === "running" ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : t.name.includes("search") || t.name.includes("recommend") ? (
                            <Search className="h-3 w-3" />
                          ) : (
                            <Wrench className="h-3 w-3" />
                          )}
                          {TOOL_LABEL[t.name] ?? t.name}
                          {t.status === "error" && " (failed)"}
                        </span>
                      ))}
                    </div>
                  )}
                  {it.jobs.length > 0 && (
                    <div className="grid gap-3">
                      {it.jobs.map((j) => (
                        <JobCard key={j.id} job={j} profile={memory?.profile ?? null} onChange={() => refreshMemory()} />
                      ))}
                    </div>
                  )}
                  {(it.text || it.streaming) && (
                    <div className="prose-chat text-sm">
                      {it.text ? <ReactMarkdown>{it.text}</ReactMarkdown> : null}
                      {it.streaming && !it.text && it.tools.every((t) => t.status !== "running") && (
                        <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />
                      )}
                    </div>
                  )}
                  {it.error && (
                    <p className="flex items-center gap-1.5 text-sm text-destructive">
                      <AlertCircle className="h-4 w-4" /> {it.error}
                    </p>
                  )}
                  {it.latencyMs != null && (
                    <p className="text-[10px] text-muted-foreground">{(it.latencyMs / 1000).toFixed(1)}s</p>
                  )}
                </div>
              ),
            )}
            <div ref={bottomRef} />
          </div>
        </div>
        <form
          className="border-t p-3"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <div className="mx-auto flex max-w-3xl items-end gap-2">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="lg:hidden"
              aria-label="Show profile"
              onClick={() => setShowProfile(!showProfile)}
            >
              <Brain className="h-4 w-4" />
            </Button>
            <Textarea
              rows={1}
              value={input}
              maxLength={4000}
              placeholder="e.g. Python backend jobs in Austin"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send(input);
                }
              }}
              className="max-h-40 min-h-[40px]"
            />
            <Button type="submit" size="icon" className="h-10 w-10 shrink-0" disabled={busy || !input.trim()} aria-label="Send">
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
            </Button>
          </div>
        </form>
      </section>

      {/* profile / memory */}
      <aside
        className={cn(
          "w-80 shrink-0 border-l bg-background",
          showProfile ? "fixed inset-y-14 right-0 z-20 block shadow-lg" : "hidden lg:block",
        )}
      >
        <ProfilePanel memory={memory} onRefresh={refreshMemory} highlight={memoryPulse} />
      </aside>
    </div>
  );
}
