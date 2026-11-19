"use client";

import { useState } from "react";
import { Loader2, Mail } from "lucide-react";
import { endpoints } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [devLink, setDevLink] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await endpoints.requestLink(email);
      setSent(true);
      setDevLink(res.dev_link);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center p-4">
      <Card className="w-full max-w-sm p-6">
        <h1 className="text-xl font-semibold">
          Job<span className="text-primary">Pilot</span>
        </h1>
        <p className="mt-1 text-sm text-muted-foreground">Sign in with a one-time link. No password.</p>
        {!sent ? (
          <form onSubmit={submit} className="mt-5 space-y-3">
            <Input type="email" required placeholder="you@example.com" value={email} onChange={(e) => setEmail(e.target.value)} />
            <Button className="w-full" disabled={busy}>
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Mail className="h-4 w-4" />} Send sign-in link
            </Button>
            {error && <p className="text-sm text-destructive">{error}</p>}
          </form>
        ) : devLink ? (
          <div className="mt-5 space-y-3 text-sm">
            <p className="text-muted-foreground">
              Demo mode: email sending is off, so here is your link (valid 15 minutes).
            </p>
            <Button asChild className="w-full">
              <a href={devLink.replace(/^https?:\/\/[^/]+/, "")}>Continue as {email}</a>
            </Button>
          </div>
        ) : (
          <p className="mt-5 text-sm">Check your inbox for a sign-in link (valid 15 minutes).</p>
        )}
      </Card>
    </main>
  );
}
