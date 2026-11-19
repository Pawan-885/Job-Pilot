"use client";

import { useEffect, useState } from "react";
import { Brain, Loader2, Pencil, Plus, X } from "lucide-react";
import { endpoints, type Memory, type Profile } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

function ListField({
  label,
  values,
  editing,
  onChange,
  placeholder,
}: {
  label: string;
  values: string[];
  editing: boolean;
  onChange: (v: string[]) => void;
  placeholder: string;
}) {
  const [draft, setDraft] = useState("");
  return (
    <div>
      <p className="mb-1 text-xs font-medium text-muted-foreground">{label}</p>
      <div className="flex flex-wrap gap-1">
        {values.length === 0 && !editing && <span className="text-xs text-muted-foreground">—</span>}
        {values.map((v) => (
          <Badge key={v} variant="secondary">
            {v}
            {editing && (
              <button aria-label={`Remove ${v}`} onClick={() => onChange(values.filter((x) => x !== v))}>
                <X className="h-3 w-3" />
              </button>
            )}
          </Badge>
        ))}
      </div>
      {editing && (
        <form
          className="mt-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            const v = draft.trim();
            if (v && !values.includes(v)) onChange([...values, v]);
            setDraft("");
          }}
        >
          <Input className="h-7 text-xs" value={draft} placeholder={placeholder} onChange={(e) => setDraft(e.target.value)} />
        </form>
      )}
    </div>
  );
}

export function ProfilePanel({
  memory,
  onRefresh,
  highlight,
}: {
  memory: Memory | null;
  onRefresh: () => Promise<void>;
  highlight: boolean;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<Profile | null>(null);
  const [saving, setSaving] = useState(false);
  const [newFact, setNewFact] = useState("");

  useEffect(() => {
    if (memory && !editing) setDraft(memory.profile);
  }, [memory, editing]);

  if (!memory || !draft) {
    return (
      <div className="flex h-full items-center justify-center text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" />
      </div>
    );
  }
  const p = editing ? draft : memory.profile;

  async function save() {
    if (!draft) return;
    setSaving(true);
    try {
      await endpoints.patchProfile({ ...draft, mode: "replace" });
      await onRefresh();
      setEditing(false);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-4">
      <div className="flex items-center justify-between">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          <Brain className={highlight ? "h-4 w-4 animate-pulse text-primary" : "h-4 w-4"} />
          What I know about you
        </h2>
        {editing ? (
          <div className="flex gap-1">
            <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
              Cancel
            </Button>
            <Button size="sm" onClick={save} disabled={saving}>
              {saving && <Loader2 className="h-3 w-3 animate-spin" />}Save
            </Button>
          </div>
        ) : (
          <Button size="sm" variant="ghost" onClick={() => setEditing(true)}>
            <Pencil className="h-3.5 w-3.5" /> Edit
          </Button>
        )}
      </div>

      <ListField label="Target roles" values={p.target_roles} editing={editing} placeholder="Add a role ↵"
        onChange={(v) => setDraft({ ...draft, target_roles: v })} />
      <ListField label="Skills" values={p.skills} editing={editing} placeholder="Add a skill ↵"
        onChange={(v) => setDraft({ ...draft, skills: v })} />
      <ListField label="Locations" values={p.locations} editing={editing} placeholder="City or state ↵"
        onChange={(v) => setDraft({ ...draft, locations: v })} />

      <div className="grid grid-cols-2 gap-3">
        <div>
          <p className="mb-1 text-xs font-medium text-muted-foreground">Remote</p>
          {editing ? (
            <select
              className="h-7 w-full rounded-md border border-input bg-background px-2 text-xs"
              value={draft.remote_pref ?? ""}
              onChange={(e) => setDraft({ ...draft, remote_pref: (e.target.value || null) as Profile["remote_pref"] })}
            >
              <option value="">—</option>
              <option value="remote">Remote</option>
              <option value="hybrid">Hybrid</option>
              <option value="onsite">On-site</option>
              <option value="any">Any</option>
            </select>
          ) : (
            <p className="text-sm">{p.remote_pref ?? "—"}</p>
          )}
        </div>
        <div>
          <p className="mb-1 text-xs font-medium text-muted-foreground">Experience (yrs)</p>
          {editing ? (
            <Input className="h-7 text-xs" type="number" min={0} max={60} value={draft.experience_years ?? ""}
              onChange={(e) => setDraft({ ...draft, experience_years: e.target.value === "" ? null : Number(e.target.value) })} />
          ) : (
            <p className="text-sm">{p.experience_years ?? "—"}</p>
          )}
        </div>
        <div className="col-span-2">
          <p className="mb-1 text-xs font-medium text-muted-foreground">Minimum salary / year</p>
          {editing ? (
            <div className="flex gap-1">
              <Input className="h-7 text-xs" type="number" min={0} value={draft.salary_min ?? ""}
                onChange={(e) => setDraft({ ...draft, salary_min: e.target.value === "" ? null : Number(e.target.value) })} />
              <Input className="h-7 w-20 text-xs" value={draft.salary_currency ?? "USD"}
                onChange={(e) => setDraft({ ...draft, salary_currency: e.target.value.toUpperCase().slice(0, 8) })} />
            </div>
          ) : (
            <p className="text-sm">
              {p.salary_min != null ? `${p.salary_min.toLocaleString()} ${p.salary_currency ?? "USD"}` : "—"}
            </p>
          )}
        </div>
      </div>

      <div>
        <p className="mb-1 text-xs font-medium text-muted-foreground">Remembered facts</p>
        {memory.facts.length === 0 && (
          <p className="text-xs text-muted-foreground">Nothing yet — I pick these up as we chat.</p>
        )}
        <ul className="space-y-1">
          {memory.facts.map((f) => (
            <li key={f.id} className="group flex items-start justify-between gap-2 rounded-md bg-muted/60 px-2 py-1 text-xs">
              <span>{f.fact}</span>
              <button
                className="opacity-0 transition-opacity group-hover:opacity-100"
                aria-label="Forget this"
                title="Forget this"
                onClick={async () => {
                  await endpoints.deleteFact(f.id);
                  await onRefresh();
                }}
              >
                <X className="h-3.5 w-3.5 text-muted-foreground hover:text-destructive" />
              </button>
            </li>
          ))}
        </ul>
        <form
          className="mt-2 flex gap-1"
          onSubmit={async (e) => {
            e.preventDefault();
            if (newFact.trim().length < 3) return;
            try {
              await endpoints.addFact(newFact.trim());
            } catch {}
            setNewFact("");
            await onRefresh();
          }}
        >
          <Input className="h-7 text-xs" value={newFact} placeholder="Add something to remember…" onChange={(e) => setNewFact(e.target.value)} />
          <Button size="icon" variant="outline" className="h-7 w-7" aria-label="Add fact">
            <Plus className="h-3.5 w-3.5" />
          </Button>
        </form>
      </div>
    </div>
  );
}
