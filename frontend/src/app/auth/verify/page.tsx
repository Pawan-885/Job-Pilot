"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import Link from "next/link";
import { Loader2 } from "lucide-react";
import { auth, endpoints } from "@/lib/api";

function Verify() {
  const params = useSearchParams();
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);
  const once = useRef(false); // React strict mode runs effects twice; the token is single-use.

  useEffect(() => {
    const token = params.get("token");
    if (!token || once.current) return;
    once.current = true;
    endpoints
      .verify(token)
      .then((s) => {
        auth.set(s.access_token, s.user);
        router.replace("/");
      })
      .catch((e: Error) => setError(e.message));
  }, [params, router]);

  return (
    <main className="flex min-h-screen items-center justify-center p-4 text-sm">
      {error ? (
        <p>
          {error}. <Link className="text-primary underline" href="/login">Request a new link</Link>
        </p>
      ) : (
        <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
      )}
    </main>
  );
}

export default function VerifyPage() {
  return (
    <Suspense>
      <Verify />
    </Suspense>
  );
}
