import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Job excerpts arrive wrapped in <job_text> tags (a prompt-injection boundary for the LLM). */
export function stripJobText(s: string | null | undefined): string {
  return (s ?? "").replace(/<\/?job_text>/g, "").trim();
}
