from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSON conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 (all expected found), 0.5 (partial), or 0.0 (none / empty expected)."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    matched = sum(1 for item in expected if _norm(item) in norm_answer)
    if matched == len(expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic lightweight quality heuristic in [0.0, 5.0] for offline mode.

    Formula:
      - Empty answer -> 0.0
      - Recall coverage component (0..3.5): 3.5 * (matched_expected / len(expected))
      - Substantive grounding component (0..1.0): 1.0 if non-refusal with >=15 chars,
        else 0.5 for honest refusal / very short answer
      - Structure & conciseness component (0..0.5): 0.5 if 10 <= len(answer) <= 600,
        else 0.25
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = _norm(cleaned)
    if expected:
        matched = sum(1 for item in expected if _norm(item) in norm_answer)
        recall_component = 3.5 * (matched / len(expected))
    else:
        recall_component = 0.0

    refusal_markers = ("chưa có thông tin", "không biết", "chưa nhớ")
    is_refusal = any(marker in norm_answer for marker in refusal_markers)
    grounding_component = 1.0 if (not is_refusal and len(cleaned) >= 15) else 0.5

    conciseness_component = 0.5 if 10 <= len(cleaned) <= 600 else 0.25

    score = recall_component + grounding_component + conciseness_component
    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using the unified protocol."""

    _ = config
    unique_users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_memory = {uid: agent.memory_file_size(uid) for uid in unique_users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{conv_idx}")
        train_thread = f"train::{conv_id}::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall::{conv_id}::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, q_item["question"])
            answer = result["response"]
            expected = q_item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)

    final_memory = sum(agent.memory_file_size(uid) for uid in unique_users)
    memory_growth_bytes = final_memory - sum(initial_memory.values())

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into a Markdown comparison table."""

    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.2f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(suite_title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    turns_count = sum(len(c.get("turns", [])) for c in conversations)
    questions_count = sum(len(c.get("recall_questions", [])) for c in conversations)
    header = (
        f"## {suite_title}\n"
        f"Dataset: `{dataset_path.name}` "
        f"({len(conversations)} conversations, {turns_count} turns, {questions_count} recall questions)\n"
    )
    return header + "\n" + format_rows(rows)


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites with isolated clean state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_path = root / "lab/raw-data/conversations.json"
    stress_path = root / "lab/raw-data/advanced_long_context.json"

    print(_run_suite("Standard Benchmark", standard_path, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress_path, config))


if __name__ == "__main__":
    main()
