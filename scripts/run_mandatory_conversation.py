"""Run the 6-turn mandatory test conversation + 1 unsupported question end-to-end."""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from src.pipeline import DriveSafeRAGPipeline

MANDATORY_TURNS = [
    "Hi, I have a 1600cc car. What will my compulsory deductible be?",
    "And what if it were a 2200cc car?",
    "Is there an option to reduce my annual premium?",
    "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
    "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
    "Can I add Zero Depreciation to the Essential plan instead?",
    "What is the exact annual premium in rupees for a 2026 Honda City?",  # Unsupported test
]


def main() -> None:
    load_dotenv()
    pipeline = DriveSafeRAGPipeline(data_dir="data", top_k=4)

    logs = []
    md_lines = ["# Mandatory Test Conversation Log\n"]

    for turn_idx, query in enumerate(MANDATORY_TURNS, start=1):
        result = pipeline.ask(query)
        sources = [
            f"{r.chunk.policy_name} (p.{r.chunk.page_number}, score={r.score:.3f})"
            for r in result.retrieved_chunks
        ]
        entry = {
            "turn": turn_idx,
            "user_query": result.user_query,
            "rewritten_query": result.rewritten_query,
            "retrieved_sources": sources,
            "response": result.response.model_dump(),
        }
        logs.append(entry)

        md_lines.append(f"## Turn {turn_idx}")
        md_lines.append(f"**User:** {result.user_query}\n")
        if result.rewritten_query != result.user_query:
            md_lines.append(f"*Rewritten retrieval query:* `{result.rewritten_query}`\n")
        md_lines.append(f"**Assistant:** {result.response.reply}\n")
        md_lines.append(f"**is_supported:** `{result.response.is_supported}`\n")
        if result.response.source_quote:
            md_lines.append(f"**View Policy Reference:**\n> {result.response.source_quote}\n")
        md_lines.append(f"**Retrieved:** {', '.join(sources)}\n")

        print(f"[Turn {turn_idx}] is_supported={result.response.is_supported} | {result.response.reply}")

    out_dir = Path("eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mandatory_conversation_log.json").write_text(
        json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "mandatory_conversation_log.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print("\nSaved logs to eval/mandatory_conversation_log.json and eval/mandatory_conversation_log.md")


if __name__ == "__main__":
    main()
