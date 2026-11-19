"""`make eval` / `make eval-smoke`: run every eval and write evals/results/SUMMARY.md.

Full:  search eval (150 queries) → memory eval (gold) → agent eval (40 cases; real LLM if a key
       is configured, otherwise the mock harness self-test, clearly labelled).
Smoke: (CI) seeds a synthetic fixture index if the DB is empty, runs the search eval on 10
       generated queries, and the 10-case agent smoke subset.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings

RESULTS = Path(__file__).parent / "results"


async def amain(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    from evals import agent_eval, memory_eval, search_eval

    llm_flag = [] if get_settings().llm_available else ["--llm", "mock"]
    summary: dict[str, Any] = {"ts": time.strftime("%Y-%m-%d %H:%M"), "smoke": a.smoke}
    if a.smoke:
        from evals.fixtures import seed_if_empty

        seeded = await asyncio.to_thread(seed_if_empty)
        summary["fixtures_seeded"] = seeded
        qfile = str(Path(__file__).parent / "data" / "search_queries_smoke.jsonl")
        args = ["--generate", "--n", "10", "--generator", "template", "--queries-file", qfile]
        summary["search"] = await search_eval.amain([*args, "--out", "search_smoke.md"])
        summary["agent"] = await agent_eval.amain(["--smoke", "--no-judge", *llm_flag])
    else:
        summary["search"] = await search_eval.amain([])
        summary["memory"] = await memory_eval.amain([])
        summary["agent"] = await agent_eval.amain(llm_flag)
    summary["agent_llm"] = "mock" if llm_flag else get_settings().llm_primary_model
    RESULTS.mkdir(exist_ok=True)
    name = "SUMMARY_smoke.json" if a.smoke else "SUMMARY.json"
    (RESULTS / name).write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {RESULTS / name}")


if __name__ == "__main__":
    asyncio.run(amain())
