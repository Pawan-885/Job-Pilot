// Typed client for the JobPilot API. The JWT lives in localStorage (simple; see DESIGN.md for the
// httpOnly-cookie alternative and why it wasn't needed for this demo).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const TOKEN_KEY = "jp_token";
const USER_KEY = "jp_user";

export type User = { id: string; email: string; name: string | null };

export type Job = {
  id: number;
  title: string;
  company: string | null;
  location: string | null;
  remote: boolean;
  experience_level: string | null;
  salary: string | null;
  skills: string[];
  posted: string | null;
  summary: string;
  score?: number;
  reasons?: Reasons;
};

export type Reasons = {
  components: Record<string, number>;
  matched_skills: string[];
  missing_skills: string[];
  location: string;
  experience: string;
  salary: string;
  feedback?: string;
};

export type Profile = {
  target_roles: string[];
  skills: string[];
  locations: string[];
  remote_pref: "remote" | "hybrid" | "onsite" | "any" | null;
  experience_years: number | null;
  salary_min: number | null;
  salary_currency: string | null;
};

export type Fact = { id: number; fact: string; category: string | null; confidence: number; created_at: string };
export type Memory = { profile: Profile; facts: Fact[] };
export type Conversation = { id: string; title: string | null; updated_at: string };
export type StoredMessage = {
  id: number;
  role: "user" | "assistant" | "tool";
  content: string;
  tool_calls: unknown;
  created_at: string;
};
export type JobCardData = {
  id: number;
  title: string;
  company: string | null;
  location: string | null;
  is_remote: boolean;
  experience_level: string | null;
  salary_min: number | null;
  salary_max: number | null;
  salary_currency: string | null;
  skills: string[];
  posted_at: string | null;
  url: string | null;
  snippet: string;
};

export const auth = {
  token: (): string | null => (typeof window === "undefined" ? null : localStorage.getItem(TOKEN_KEY)),
  user: (): User | null => {
    if (typeof window === "undefined") return null;
    const raw = localStorage.getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as User) : null;
  },
  set(token: string, user: User) {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  },
  clear() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  },
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("content-type")) headers.set("content-type", "application/json");
  const token = auth.token();
  if (token) headers.set("authorization", `Bearer ${token}`);
  const res = await fetch(`${API_URL}${path}`, { ...init, headers });
  if (res.status === 401 && typeof window !== "undefined") {
    auth.clear();
    window.location.href = "/login";
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        // FastAPI validation error → first human-readable message, without "Value error, " noise.
        msg = String(body.detail[0].msg).replace(/^Value error, /, "");
      }
    } catch {}
    throw new ApiError(res.status, msg);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const endpoints = {
  requestLink: (email: string) =>
    api<{ sent: boolean; dev_link: string | null }>("/auth/request-link", {
      method: "POST",
      body: JSON.stringify({ email }),
    }),
  verify: (token: string) =>
    api<{ access_token: string; user: User }>("/auth/verify", { method: "POST", body: JSON.stringify({ token }) }),
  memory: () => api<Memory>("/me/memory"),
  patchProfile: (p: Partial<Profile> & { mode?: "add" | "replace" }) =>
    api<Profile>("/me/profile", { method: "PATCH", body: JSON.stringify(p) }),
  addFact: (fact: string) => api<Fact>("/me/memory/facts", { method: "POST", body: JSON.stringify({ fact }) }),
  deleteFact: (id: number) => api<void>(`/me/memory/facts/${id}`, { method: "DELETE" }),
  saved: () => api<{ job: JobCardData; saved_at: string }[]>("/me/saved"),
  interact: (jobId: number, type: "clicked" | "saved" | "unsaved" | "dismissed" | "applied", reason?: string) =>
    api<{ status: string }>(`/jobs/${jobId}/interactions`, { method: "POST", body: JSON.stringify({ type, reason }) }),
  conversations: () => api<Conversation[]>("/conversations"),
  messages: (id: string) => api<StoredMessage[]>(`/conversations/${id}/messages`),
  deleteConversation: (id: string) => api<void>(`/conversations/${id}`, { method: "DELETE" }),
};

/** Convert the search endpoint's card shape to the agent's Job shape (saved page). */
export function cardToJob(c: JobCardData): Job {
  const cur = c.salary_currency ?? "USD";
  const sym = cur === "USD" ? "$" : `${cur} `;
  let salary: string | null = null;
  if (c.salary_min != null || c.salary_max != null) {
    const lo = c.salary_min ?? c.salary_max!;
    const hi = c.salary_max ?? c.salary_min!;
    salary = lo === hi ? `${sym}${lo.toLocaleString()}/yr` : `${sym}${lo.toLocaleString()}–${sym}${hi.toLocaleString()}/yr`;
  }
  return {
    id: c.id,
    title: c.title,
    company: c.company,
    location: c.location,
    remote: c.is_remote,
    experience_level: c.experience_level,
    salary,
    skills: c.skills,
    posted: c.posted_at ? c.posted_at.slice(0, 10) : null,
    summary: c.snippet,
  };
}
