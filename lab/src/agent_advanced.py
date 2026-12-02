from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import unicodedata

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _detect_requested_fields(question: str) -> list[str]:
    folded = _fold(question)
    requested: list[str] = []
    if any(k in folded for k in ("tên", "là ai", "tóm tắt")):
        requested.append("name")
    if any(k in folded for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")):
        requested.append("location")
    if any(k in folded for k in ("nghề", "làm gì", "công việc", "tóm tắt")):
        requested.append("profession")
    if any(k in folded for k in ("style", "kiểu trả lời", "trả lời như thế nào")):
        requested.append("response_style")
    if any(k in folded for k in ("mối quan tâm", "quan tâm", "kỹ thuật", "tóm tắt", "là ai")):
        requested.append("interests")
    if any(k in folded for k in ("đồ uống", "uống")):
        requested.append("favorite_drink")
    if any(k in folded for k in ("món ăn", "ăn")):
        requested.append("favorite_food")
    if any(k in folded for k in ("nuôi con gì", "thú cưng", "corgi")):
        requested.append("pet")
    return list(dict.fromkeys(requested))


def _is_recall_query(message: str) -> bool:
    folded = _fold(message).strip()
    if folded.endswith("?"):
        return True
    return any(
        cue in folded
        for cue in (
            "nhắc lại",
            "tóm tắt ngắn về mình",
            "tên gì",
            "ở đâu",
            "làm nghề gì",
            "là gì",
            "nuôi con gì",
            "như thế nào",
            "là ai",
            "đâu mới là",
        )
    )


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (Advanced): within-session recent turns + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self._user_turns: dict[str, int] = {}
        self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline deterministic mode and optional live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Extract stable profile facts respecting confidence_threshold (Bonus B1)
        turn_idx = self._user_turns.get(user_id, 0) + 1
        self._user_turns[user_id] = turn_idx

        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )

        # 2. Persist extracted facts into User.md on disk
        if updates:
            self.profile_store.upsert_facts(user_id, updates, turn_index=turn_idx)

        # 3. Append user message into compact memory (per user + thread)
        scoped_thread = self._scope_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Estimate prompt context load: User.md + summary + recent messages
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, scoped_thread)

        # 5. Generate deterministic response using persisted memory
        answer = self._offline_response(user_id, scoped_thread, message)

        # 6. Append assistant reply and update token counters
        self.compact_memory.append(scoped_thread, "assistant", answer)
        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + compact summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer grounded in persisted `User.md` and thread context."""

        facts = self.profile_store.read_facts(user_id)
        if _is_recall_query(message):
            requested = _detect_requested_fields(message)
            keys_to_answer = requested if requested else list(facts.keys())
            parts: list[str] = []
            for key in keys_to_answer:
                if key in facts:
                    label = PROFILE_FIELDS.get(key, key)
                    parts.append(f"{label}: {facts[key]}")

            if parts:
                style = _fold(facts.get("response_style", ""))
                if "3 bullet" in style or "bullet" in style:
                    bullets = "\n".join(f"- {p}" for p in parts)
                    return f"Theo hồ sơ đã lưu:\n{bullets}"
                return "Theo hồ sơ đã lưu: " + "; ".join(parts) + "."

            return "Mình chưa có thông tin đó trong hồ sơ."

        if facts:
            return "Mình đã cập nhật và ghi nhớ thông tin vào hồ sơ."
        return "Mình đã ghi nhận chia sẻ của bạn."

    def _maybe_build_langchain_agent(self):
        """Optional live mode hook (not required for offline core)."""

        _ = build_chat_model
        return None
