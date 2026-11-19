"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Bookmark, Compass, LogOut } from "lucide-react";
import { auth, type User } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

/** Client-side auth gate + top nav for signed-in pages. */
export function AppShell({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const path = usePathname();
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const u = auth.user();
    if (!auth.token() || !u) {
      router.replace("/login");
      return;
    }
    setUser(u);
    setReady(true);
  }, [router]);

  if (!ready) return null;
  const link = (href: string, label: string, Icon: typeof Compass) => (
    <Link
      href={href}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm hover:bg-accent",
        path === href && "bg-accent font-medium",
      )}
    >
      <Icon className="h-4 w-4" /> {label}
    </Link>
  );
  return (
    <div className="min-h-screen">
      <header className="flex h-14 items-center justify-between border-b px-4">
        <div className="flex items-center gap-4">
          <Link href="/" className="font-semibold tracking-tight">
            Job<span className="text-primary">Pilot</span>
          </Link>
          <nav className="flex gap-1">
            {link("/", "Chat", Compass)}
            {link("/saved", "Saved", Bookmark)}
          </nav>
        </div>
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <span className="hidden sm:inline">{user?.email}</span>
          <Button
            variant="ghost"
            size="icon"
            aria-label="Sign out"
            title="Sign out"
            onClick={() => {
              auth.clear();
              router.replace("/login");
            }}
          >
            <LogOut className="h-4 w-4" />
          </Button>
        </div>
      </header>
      {children}
    </div>
  );
}
