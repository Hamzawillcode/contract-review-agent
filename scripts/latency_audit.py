"""Split an agent run's end-to-end latency into model time and retry waits.

    python scripts/latency_audit.py experiments/agent/runs/RUN experiments/agent/runs/REPLAY

RUN is the measured run (its wall-clock seconds). REPLAY is the same contracts re-run entirely
from the response cache (`cra agent eval --run REPLAY` with an invalid API key, so a cache miss
fails instead of calling the API). Each cached reply keeps the retries, retry wait and call time of
the original call, and usage now sums them per contract, so the replay's report.usage gives them for
RUN's calls. Writes RUN/report/latency_audit.md.

    --later-config  REPLAY is a later configuration of the same contracts (E2E-v2 replays E2E-v1's
                    calls plus the presence check and the long-context revision): those calls are
                    subtracted and the outcome check is skipped. Approximate: redline calls can differ
                    when the check withdraws a clause.

Sums are over calls: RAG runs four clause extractions in parallel, so its summed call time and waits
can exceed its wall time; long context is mostly sequential (extraction, revision, check, redlines).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

NAMES = {"rag": "RAG", "long_context": "Long context"}


def records(run_dir: Path, mode: str) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted((run_dir / mode).glob("*.json"))}


def main() -> int:
    run_dir, replay_dir = Path(sys.argv[1]), Path(sys.argv[2])
    later = "--later-config" in sys.argv
    lines = ["| Mode | Contract | Wall clock (s) | LLM calls | Retries | Retry wait, summed (s) | Successful call time, summed (s) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    summary = []
    for mode in ("rag", "long_context"):
        measured, replayed = records(run_dir, mode), records(replay_dir, mode)
        walls, waits, api = [], [], []
        for doc, record in measured.items():
            usage = dict(replayed[doc]["report"]["usage"])
            if later:  # remove the calls RUN did not make
                extra = [replayed[doc]["report"].get("presence_check", {}).get("usage") or {}]
                extra.append(((replayed[doc].get("long_context") or {}).get("revision") or {}).get("usage") or {})
                for e in extra:
                    for key in ("calls", "retries", "retry_wait_seconds", "api_seconds"):
                        usage[key] = usage.get(key, 0) - e.get(key, 0)
            elif replayed[doc]["report"]["n_present"] != record["report"]["n_present"]:
                raise SystemExit(f"replay differs from the run for {doc} ({mode}): not a pure cache replay")
            walls.append(record["wall_seconds"])
            waits.append(usage.get("retry_wait_seconds", 0.0))
            api.append(usage.get("api_seconds", 0.0))
            lines.append(f"| {NAMES[mode]} | {doc[5:45]} | {record['wall_seconds']:.0f} | {usage['calls']} | {usage.get('retries', 0)} | "
                         f"{waits[-1]:.0f} | {api[-1]:.0f} |")
        summary.append(f"| {NAMES[mode]} | {statistics.median(walls):.0f} | {statistics.median(waits):.0f} | {statistics.median(api):.0f} |")
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    text = ("| Mode | Wall clock, median (s) | Retry wait, median (s) | Successful call time, median (s) |\n| --- | ---: | ---: | ---: |\n"
            + "\n".join(summary) + "\n\n" + "\n".join(lines) + "\n")
    (out / "latency_audit.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
