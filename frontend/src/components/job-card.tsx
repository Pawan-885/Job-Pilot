"use client";

import { useState } from "react";
import { Bookmark, BookmarkCheck, ChevronDown, ChevronUp, MapPin, ThumbsDown, Wallet } from "lucide-react";
import { endpoints, type Job, type Profile } from "@/lib/api";
import { cn, stripJobText } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

const COMPONENT_LABELS: Record<string, string> = {
  relevance: "Relevance",
  skills: "Skills",
  location: "Location",
  experience: "Level",
  salary: "Salary",
  recency: "Fresh",
  feedback: "Feedback",
};

function level(l: string | null) {
  return l ? l.replace("_", "-").replace(/^\w/, (c) => c.toUpperCase()) : null;
}

/** "Why this fits": server reasons when the job came from recommend_jobs, else a client-side
 *  skill match against the profile (search results have no per-user scoring). */
function WhyItFits({ job, profile }: { job: Job; profile: Profile | null }) {
  const r = job.reasons;
  if (r) {
    return (
      <div className="space-y-2 text-xs">
        <ul className="space-y-0.5 text-muted-foreground">
          {r.matched_skills.length > 0 && (
            <li>
              <span className="text-foreground">Skills you have:</span> {r.matched_skills.join(", ")}
            </li>
          )}
          <li>{r.location}</li>
          <li>{r.experience}</li>
          <li>{r.salary}</li>
          {r.feedback && <li>{r.feedback}</li>}
        </ul>
        <div className="grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-4">
          {Object.entries(r.components).map(([k, v]) => (
            <div key={k} title={`${COMPONENT_LABELS[k] ?? k}: ${v.toFixed(2)}`}>
              <div className="flex justify-between text-[10px] text-muted-foreground">
                <span>{COMPONENT_LABELS[k] ?? k}</span>
                <span>{Math.round(v * 100)}</span>
              </div>
              <div className="h-1 rounded bg-muted">
                <div className="h-1 rounded bg-primary" style={{ width: `${Math.round(v * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }
  const mine = new Set((profile?.skills ?? []).map((s) => s.toLowerCase()));
  const matched = job.skills.filter((s) => mine.has(s.toLowerCase()));
  if (!matched.length) return null;
  return (
    <p className="text-xs text-muted-foreground">
      <span className="text-foreground">Skills you have:</span> {matched.join(", ")}
    </p>
  );
}

export function JobCard({
  job,
  profile,
  initialState = null,
  onChange,
}: {
  job: Job;
  profile: Profile | null;
  initialState?: "saved" | "dismissed" | null;
  onChange?: (state: "saved" | "dismissed" | null) => void;
}) {
  const [state, setState] = useState<"saved" | "dismissed" | null>(initialState);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);

  async function act(next: "saved" | "dismissed" | null) {
    setBusy(true);
    try {
      await endpoints.interact(job.id, next === null ? "unsaved" : next);
      setState(next);
      onChange?.(next);
    } finally {
      setBusy(false);
    }
  }

  const mine = new Set((profile?.skills ?? []).map((s) => s.toLowerCase()));
  return (
    <Card className={cn("p-4 transition-opacity", state === "dismissed" && "opacity-50")}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-semibold leading-tight">{job.title}</h3>
            <span className="text-xs text-muted-foreground">#{job.id}</span>
            {job.score != null && <Badge variant="default">{Math.round(job.score * 100)}% match</Badge>}
          </div>
          <p className="text-sm text-muted-foreground">{job.company ?? "Company not listed"}</p>
        </div>
        <div className="flex shrink-0 gap-1">
          <Button
            size="icon"
            variant={state === "saved" ? "default" : "ghost"}
            disabled={busy}
            onClick={() => act(state === "saved" ? null : "saved")}
            aria-label={state === "saved" ? "Unsave job" : "Save job"}
            title={state === "saved" ? "Saved" : "Save"}
          >
            {state === "saved" ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
          </Button>
          <Button
            size="icon"
            variant="ghost"
            disabled={busy || state === "dismissed"}
            onClick={() => act("dismissed")}
            aria-label="Not interested"
            title="Not interested"
          >
            <ThumbsDown className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1">
          <MapPin className="h-3.5 w-3.5" />
          {job.remote ? "Remote" : job.location ?? "Location not listed"}
          {job.remote && job.location && job.location !== "United States" ? ` · ${job.location}` : ""}
        </span>
        <span className="inline-flex items-center gap-1">
          <Wallet className="h-3.5 w-3.5" />
          {job.salary ?? "Salary not listed"}
        </span>
        {level(job.experience_level) && <span>{level(job.experience_level)}</span>}
        {job.posted && <span>Posted {job.posted}</span>}
      </div>

      {job.skills.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1">
          {job.skills.slice(0, 8).map((s) => (
            <Badge key={s} variant={mine.has(s.toLowerCase()) ? "success" : "outline"}>
              {s}
            </Badge>
          ))}
        </div>
      )}

      <div className="mt-3 rounded-md bg-muted/60 p-2.5">
        <p className="mb-1 text-xs font-medium">Why this fits</p>
        <WhyItFits job={job} profile={profile} />
        {!job.reasons && !(profile?.skills ?? []).length && (
          <p className="text-xs text-muted-foreground">Tell me your skills to see how you match.</p>
        )}
      </div>

      <button
        className="mt-2 inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
        onClick={() => {
          if (!open) endpoints.interact(job.id, "clicked").catch(() => {});
          setOpen(!open);
        }}
      >
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        {open ? "Hide" : "Show"} posting excerpt
      </button>
      {open && <p className="mt-1 whitespace-pre-line text-xs text-muted-foreground">{stripJobText(job.summary)}</p>}
    </Card>
  );
}
