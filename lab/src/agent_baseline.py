from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import unicodedata

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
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
    if any(k in folded for k in ("mối quan tâm", "quan tâm", "kỹ thuật", "tóm tắt")):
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
        )
    )


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent profile, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to offline deterministic path (or live path if enabled)."""

        # Baseline strictly scopes memory by thread_id and never persists by user_id.
        _ = user_id
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        _ = thread_id
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        _ = user_id
        return 0

    def _session_facts(self, session: SessionState) -> dict[str, str]:
        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(msg.get("content", ""))
            for k, v in updates.items():
                facts[k] = v
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt tokens processed for this turn = full uncompressed thread history + current user message
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        if _is_recall_query(message):
            facts = self._session_facts(session)
            requested = _detect_requested_fields(message)
            parts: list[str] = []
            for key in requested or list(facts.keys()):
                if key in facts:
                    label = PROFILE_FIELDS.get(key, key)
                    parts.append(f"{label}: {facts[key]}")
            if parts:
                answer = "Trong phiên hiện tại, mình ghi nhận: " + "; ".join(parts) + "."
            else:
                answer = "Mình chưa có thông tin đó trong phiên hiện tại."
        else:
            answer = "Mình đã ghi nhận thông tin bạn vừa chia sẻ trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": answer})
        session.token_usage += estimate_tokens(message) + estimate_tokens(answer)

        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode hook (not required for offline core)."""

        _ = build_chat_model
        return None
