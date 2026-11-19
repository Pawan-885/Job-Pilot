"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Loader2 } from "lucide-react";
import { cardToJob, endpoints, type Job, type Profile } from "@/lib/api";
import { AppShell } from "@/components/app-shell";
import { JobCard } from "@/components/job-card";

function SavedJobs() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);

  useEffect(() => {
    endpoints.saved().then((rows) => setJobs(rows.map((r) => cardToJob(r.job))));
    endpoints.memory().then((m) => setProfile(m.profile)).catch(() => {});
  }, []);

  return (
    <main className="mx-auto max-w-3xl px-4 py-6">
      <h1 className="text-xl font-semibold">Saved jobs</h1>
      {jobs === null ? (
        <Loader2 className="mt-6 h-5 w-5 animate-spin text-muted-foreground" />
      ) : jobs.length === 0 ? (
        <p className="mt-4 text-sm text-muted-foreground">
          Nothing saved yet. <Link href="/" className="text-primary underline">Ask JobPilot</Link> for jobs and
          bookmark the ones you like.
        </p>
      ) : (
        <div className="mt-4 grid gap-3">
          {jobs.map((j) => (
            <JobCard
              key={j.id}
              job={j}
              profile={profile}
              initialState="saved"
              onChange={(s) => {
                if (s !== "saved") setJobs((prev) => prev?.filter((x) => x.id !== j.id) ?? null);
              }}
            />
          ))}
        </div>
      )}
    </main>
  );
}

export default function SavedPage() {
  return (
    <AppShell>
      <SavedJobs />
    </AppShell>
  );
}
