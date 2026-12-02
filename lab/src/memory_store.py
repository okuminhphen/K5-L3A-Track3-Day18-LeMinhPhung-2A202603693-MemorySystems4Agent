from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {
    unicodedata.normalize("NFC", label).casefold(): key
    for key, label in PROFILE_FIELDS.items()
}

_QUESTION_MARKERS = (
    "phải không",
    "đúng không",
    "có biết",
    "là gì",
    "ở đâu",
    "tên gì",
    "làm nghề gì",
    "nuôi con gì",
    "như thế nào",
    "nhắc lại",
    "thử nhớ lại",
    "đâu mới là",
    "còn ở",
    "có sống ở",
)

_HEDGE_MARKERS = (
    "có thể",
    "hình như",
    "chắc là",
    "có lẽ",
    "đang cân nhắc",
    "chưa chắc",
    "tạm đoán",
    "dự định",
)

_LOCATION_NOISE_MARKERS = (
    "đi họp",
    "bay ra họp",
    "công tác",
    "không sống ở đó",
    "không phải nơi ở",
    "ví dụ cũ",
    "đừng lấy",
)

_PROFESSION_NOISE_MARKERS = (
    "câu đùa",
    "đùa với",
    "đừng nói",
    "thông tin cũ",
)

_TECH_INTEREST_KEYWORDS = (
    "python",
    "ai ứng dụng",
    "ai agent",
    "ai",
    "mlops",
    "rag",
    "evaluation",
    "benchmark memory",
    "memory architecture",
    "async python",
    "machine learning",
    "deep learning",
    "llm",
    "langchain",
    "langgraph",
    "backend",
    "data engineering",
    "rust",
    "golang",
    "typescript",
    "docker",
    "kubernetes",
)

_STYLE_MARKERS = (
    "ngắn gọn",
    "ngắn",
    "3 bullet",
    "bullet ngắn",
    "có bullet",
    "rõ ý",
    "có cấu trúc",
    "ví dụ thực tế",
    "ví dụ thực chiến",
    "trade-off",
    "số liệu minh họa",
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimator (~4 chars per token).

    Returns 0 for empty/whitespace-only text and a positive int otherwise.
    Shared across BaselineAgent, AdvancedAgent, CompactMemoryManager, and Benchmark.
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _sanitize_user_id(user_id: str) -> str:
    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    raw = user_id.strip()
    if not raw:
        raise ValueError("user_id must not be empty")
    if ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
        raise ValueError(f"Unsafe user_id: {user_id!r}")
    if re.fullmatch(r"[A-Za-z0-9_-]+", raw):
        return raw
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{slug}_{digest}"


def _format_profile_markdown(user_id: str, facts: dict[str, str], metadata: dict[str, dict[str, int]] | None = None) -> str:
    lines = [f"# User Profile: {user_id}", ""]
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
        k for k in facts if k not in PROFILE_FIELDS
    ]
    for key in ordered_keys:
        value = normalize_text(facts[key])
        if not value:
            continue
        label = PROFILE_FIELDS.get(key, key)
        meta_suffix = ""
        if metadata and key in metadata:
            last_seen = metadata[key].get("last_seen_turn")
            count = metadata[key].get("mentions", 1)
            if last_seen is not None:
                meta_suffix = f" <!-- turn:{last_seen};mentions:{count} -->"
        lines.append(f"- **{label}** (`{key}`): {value}{meta_suffix}")
    return "\n".join(lines) + "\n"


def parse_profile_facts(markdown_text: str) -> dict[str, str]:
    """Parse structured facts from a `User.md` markdown string."""

    facts: dict[str, str] = {}
    if not markdown_text:
        return facts
    for raw_line in markdown_text.splitlines():
        line = re.sub(r"\s*<!--.*?-->\s*$", "", raw_line).strip()
        if not line.startswith("-"):
            continue
        m = re.match(r"^-\s+\*\*(.+?)\*\*\s+\(`([^`]+)`\):\s*(.+)$", line)
        if m:
            key = m.group(2).strip()
            val = normalize_text(m.group(3))
            if val:
                facts[key] = val
            continue
        m_simple = re.match(r"^-\s+([^:]+):\s*(.+)$", line)
        if m_simple:
            raw_key = normalize_text(m_simple.group(1)).strip("*` ")
            key = _LABEL_TO_KEY.get(_fold(raw_key), raw_key)
            val = normalize_text(m_simple.group(2))
            if val:
                facts[key] = val
    return facts


def _parse_profile_metadata(markdown_text: str) -> dict[str, dict[str, int]]:
    meta: dict[str, dict[str, int]] = {}
    if not markdown_text:
        return meta
    for raw_line in markdown_text.splitlines():
        m = re.match(
            r"^-\s+\*\*(.+?)\*\*\s+\(`([^`]+)`\):.*?<!--\s*turn:(\d+);mentions:(\d+)\s*-->\s*$",
            raw_line.strip(),
        )
        if m:
            meta[m.group(2).strip()] = {
                "last_seen_turn": int(m.group(3)),
                "mentions": int(m.group(4)),
            }
    return meta


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_id = _sanitize_user_id(user_id)
        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / safe_id / "User.md")
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Profile path escapes root_dir for user_id={user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        *,
        turn_index: int | None = None,
    ) -> Path:
        if not updates:
            return self.path_for(user_id)
        existing_text = self.read_text(user_id)
        facts = parse_profile_facts(existing_text)
        metadata = _parse_profile_metadata(existing_text) if turn_index is not None else None

        for key, new_val in updates.items():
            cleaned = normalize_text(new_val)
            if not cleaned:
                continue
            if key == "interests" and key in facts:
                existing_items = [x.strip() for x in facts[key].split(",") if x.strip()]
                seen = {_fold(x) for x in existing_items}
                for item in [x.strip() for x in cleaned.split(",") if x.strip()]:
                    if _fold(item) not in seen:
                        existing_items.append(item)
                        seen.add(_fold(item))
                facts[key] = ", ".join(existing_items)
            elif key == "response_style" and key in facts:
                existing_items = [x.strip() for x in facts[key].split(",") if x.strip()]
                seen = {_fold(x) for x in existing_items}
                for item in [x.strip() for x in cleaned.split(",") if x.strip()]:
                    if _fold(item) not in seen:
                        existing_items.append(item)
                        seen.add(_fold(item))
                facts[key] = ", ".join(existing_items[:6])
            else:
                facts[key] = cleaned

            if metadata is not None and turn_index is not None:
                prev = metadata.get(key, {"last_seen_turn": turn_index, "mentions": 0})
                metadata[key] = {
                    "last_seen_turn": turn_index,
                    "mentions": prev.get("mentions", 0) + 1,
                }

        content = _format_profile_markdown(user_id, facts, metadata=metadata)
        return self.write_text(user_id, content)

    def apply_decay(
        self,
        user_id: str,
        current_turn: int,
        max_stale_turns: int,
        min_mentions_to_protect: int = 3,
        protected_keys: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Bonus B2: controlled memory decay for stale, low-reinforcement facts.

        Drops facts whose age `(current_turn - last_seen_turn) > max_stale_turns`
        unless they are in `protected_keys` or have `mentions >= min_mentions_to_protect`.
        Returns the list of decayed keys.
        """

        existing_text = self.read_text(user_id)
        if not existing_text:
            return []
        facts = parse_profile_facts(existing_text)
        metadata = _parse_profile_metadata(existing_text)
        decayed: list[str] = []
        for key in list(facts.keys()):
            if key in protected_keys:
                continue
            info = metadata.get(key)
            if not info:
                continue
            age = current_turn - info["last_seen_turn"]
            if age > max_stale_turns and info["mentions"] < min_mentions_to_protect:
                del facts[key]
                metadata.pop(key, None)
                decayed.append(key)
        if decayed:
            self.write_text(user_id, _format_profile_markdown(user_id, facts, metadata=metadata))
        return decayed


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    folded = _fold(s)
    # Ignore imperative/recall prompts asking the agent to recite or confirm
    if any(
        folded.startswith(prefix)
        for prefix in (
            "bạn có biết",
            "bạn có thể nhắc",
            "nhắc lại",
            "tóm tắt ngắn về mình",
            "sang thread mới",
            "hiện tại mình đang ở đâu",
            "hiện tại mình làm nghề gì",
            "mình tên gì",
            "bạn thử nhớ lại",
        )
    ):
        return True
    return False


def _sentence_confidence(sentence: str, is_correction: bool = False) -> float:
    folded = _fold(sentence)
    if any(marker in folded for marker in _HEDGE_MARKERS):
        return 0.45
    if is_correction:
        return 0.95
    return 0.9


def _clean_extracted_value(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = re.split(
        r"\s*(?:[.;!?]|,\s*(?:và|nhưng|chứ|hiện|mình|tôi|còn|để|nên|khi|vì|dù|nữa)|"
        r"\s+chứ\s+không|\s+không\s+còn|\s+nhưng\s+|\s+dù\s+trước\s+đó|"
        r"\s+cho\s+(?:một|startup|nhóm|team|công\s+ty)|\s+ở\s+tại|"
        r"\s+mỗi\s+ngày|\s+nữa\b|\s+nhé\b|\s+nha\b)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return cleaned.strip(" ,.:;\"'()[]")


def _extract_location(sentence: str) -> tuple[str, bool] | None:
    folded = _fold(sentence)
    if any(marker in folded for marker in _LOCATION_NOISE_MARKERS):
        return None
    if any(q in folded for q in ("ở đâu", "có sống ở")) or re.search(r"\bcòn\s+ở\s+.+\s+không\b", folded):
        return None

    # 1. Explicit correction: "từ <old> sang <new>"
    m_transfer = re.search(
        r"(?:cập\s+nhật|chuyển)\s+(?:từ\s+.+?\s+)?sang\s+(?:sống\s+ở\s+|ở\s+)?(.+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m_transfer:
        locs = find_known_locations(m_transfer.group(1))
        if locs:
            return locs[0][0], True

    # 2. Split positive vs negative clauses when contrast/negation is present
    # e.g. "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế."
    # e.g. "giờ mình đang ở Huế chứ không còn ở Đà Nẵng"
    # e.g. "Lúc đầu mình nói hiện ở Huế, nhưng thực ra ... làm việc ở Đà Nẵng"
    # e.g. "mình đang ở Đà Nẵng trong giai đoạn này dù trước đó có nhắc Huế"
    has_correction = any(
        kw in folded
        for kw in ("không còn ở", "chứ không", "nhưng thực ra", "đính chính", "chuyển sang", "dù trước đó")
    )

    candidate_text = sentence
    if "nhưng thực ra" in folded:
        idx = folded.index("nhưng thực ra")
        candidate_text = sentence[idx:]
    elif "chứ không" in folded:
        idx = folded.index("chứ không")
        candidate_text = sentence[:idx]
    elif "dù trước đó" in folded:
        idx = folded.index("dù trước đó")
        candidate_text = sentence[:idx]
    elif "không còn ở" in folded:
        # Take the clause after the comma/giờ/chuyển if present
        parts = re.split(r"[,;]", sentence)
        positive_parts = [p for p in parts if "không còn" not in _fold(p)]
        candidate_text = " ".join(positive_parts)

    cand_folded = _fold(candidate_text)
    if not any(
        cue in cand_folded
        for cue in (
            "sống ở",
            "đang ở",
            "hiện ở",
            "mình ở",
            "tôi ở",
            "vẫn ở",
            "làm việc ở",
            "nơi ở hiện tại là",
            "nơi ở là",
            "chuyển sang",
        )
    ):
        return None

    locs = find_known_locations(candidate_text)
    if locs:
        return locs[-1][0], has_correction

    # Fallback for cities not in KNOWN_LOCATIONS
    m_city = re.search(
        r"(?:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+ở|nơi\s+ở\s+hiện\s+tại\s+là)\s+([A-ZÀ-Ỵ][\wÀ-ỹ\s.-]{1,30})",
        candidate_text,
    )
    if m_city:
        city = _clean_extracted_value(m_city.group(1))
        if city:
            return city, has_correction
    return None


def _extract_profession(sentence: str) -> tuple[str, bool] | None:
    folded = _fold(sentence)
    if any(q in folded for q in ("làm nghề gì", "nghề nghiệp của mình là gì")):
        return None

    # Ignore jokes / warnings about old profession unless sentence also states current profession
    if any(marker in folded for marker in ("câu đùa", "đùa với")):
        # Check if same sentence explicitly re-affirms real profession (e.g. "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer.")
        m_real = re.search(
            r"nghề(?:\s+nghiệp)?(?:\s+của\s+mình)?(?:\s+hiện\s+tại)?\s+vẫn\s+là\s+([^.,;!?]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if m_real:
            val = _clean_extracted_value(m_real.group(1))
            if val:
                return val, True
        return None

    if "đừng nói" in folded and "thông tin cũ" in folded:
        return None

    # Correction: "không còn làm X nữa, giờ chuyển sang Y"
    m_corr1 = re.search(
        r"không\s+còn\s+(?:làm|là)\s+.+?(?:giờ\s+)?chuyển\s+sang\s+(?:làm\s+)?([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m_corr1:
        val = _clean_extracted_value(m_corr1.group(1))
        if val:
            return val, True

    # Correction: "làm X chứ không còn là Y"
    m_corr2 = re.search(
        r"(?:mình\s+làm|đang\s+làm|nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?\s+là)\s+([^.,;!?]+?)\s+chứ\s+không\s+còn",
        sentence,
        flags=re.IGNORECASE,
    )
    if m_corr2:
        val = _clean_extracted_value(m_corr2.group(1))
        if val:
            return val, True

    # Standard statements
    patterns = (
        r"nghề(?:\s+nghiệp)?(?:\s+của\s+mình)?(?:\s+hiện\s+tại)?(?:\s+thì)?(?:\s+vẫn)?\s+(?:là|:)\s+([^.,;!?]+)",
        r"(?:mình|tôi)\s+(?:đang\s+làm|làm\s+nghề)\s+([^.,;!?]+)",
        r"(?:và|hiện)\s+(?:đang\s+)?làm\s+([^.,;!?]+)",
        r"\bnghề\s+(?!nghiệp\b|cũ\b|mới\b|hiện\b)([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{2,40})",
        r"(?:mình|tôi)\s+làm\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{2,40})",
    )
    for pat in patterns:
        m = re.search(pat, sentence, flags=re.IGNORECASE)
        if not m:
            continue
        val = _clean_extracted_value(m.group(1))
        val_fold = _fold(val)
        # Filter out non-profession phrases like "việc từ xa", "việc ở quán", "sạch benchmark", "nghiệp mới"
        if not val or len(val) < 3:
            continue
        if val_fold.startswith(("nghiệp", "cũ", "mới", "hiện tại")):
            continue
        if any(
            bad in val_fold
            for bad in ("việc từ xa", "việc ở", "sạch", "benchmark", "test", "gì", "cái", "phần")
        ):
            continue
        return val, ("vẫn là" in folded)
    return None


def _extract_name(sentence: str) -> str | None:
    folded = _fold(sentence)
    if any(q in folded for q in ("tên gì", "tên mình là gì", "nhắc lại tên")):
        return None
    patterns = (
        r"(?:mình|tôi)\s+tên\s+(?:là\s+)?([^.,;!?]+)",
        r"tên\s+(?:mình|tôi|của\s+mình)\s+là\s+([^.,;!?]+)",
        r"\btên\s+([A-ZÀ-Ỵ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỵ][\wÀ-ỹ]*){0,3})",
    )
    for pat in patterns:
        m = re.search(pat, sentence, flags=re.IGNORECASE if pat.startswith("(?:") or pat.startswith("tên") else 0)
        if m:
            val = _clean_extracted_value(m.group(1))
            if val and _fold(val) not in ("gì", "bơ"):
                return val
    return None


def _extract_response_style(sentence: str) -> str | None:
    folded = _fold(sentence)
    if not any(
        cue in folded
        for cue in (
            "trả lời",
            "style trả lời",
            "cách giải thích",
            "cách trình bày",
            "giải thích kỹ thuật",
        )
    ):
        return None
    if any(q in folded for q in ("như thế nào", "nhắc lại style", "hỏi lại về style")):
        return None

    found: list[str] = []
    for marker in _STYLE_MARKERS:
        if marker in folded:
            # Avoid duplicating "ngắn" when "ngắn gọn" or "bullet ngắn" already matched
            if marker == "ngắn" and any("ngắn" in f for f in found):
                continue
            found.append(marker)
    if found:
        return ", ".join(found)
    return None


def _extract_interests(sentence: str) -> str | None:
    folded = _fold(sentence)
    if not any(
        cue in folded
        for cue in ("thích", "quan tâm", "học thêm về", "đọc về", "ôn lại", "viết code")
    ):
        return None
    found: list[str] = []
    # Match canonical tech keywords
    canonical_map = {
        "python": "Python",
        "ai ứng dụng": "AI ứng dụng",
        "ai agent": "AI agent",
        "ai": "AI",
        "mlops": "MLOps",
        "rag": "RAG",
        "evaluation": "evaluation",
        "benchmark memory": "benchmark memory",
        "memory architecture": "memory architecture",
        "async python": "async Python",
        "machine learning": "Machine Learning",
        "deep learning": "Deep Learning",
        "llm": "LLM",
        "langchain": "LangChain",
        "langgraph": "LangGraph",
    }
    for kw in _TECH_INTEREST_KEYWORDS:
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", folded):
            label = canonical_map.get(kw, kw)
            if label not in found:
                found.append(label)
    return ", ".join(found) if found else None


def _extract_favorite_drink(sentence: str) -> str | None:
    folded = _fold(sentence)
    if any(q in folded for q in ("là gì", "thử nhớ lại", "hỏi lại về đồ uống")):
        return None
    m = re.search(
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:là|:)\s+([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m:
        return _clean_extracted_value(m.group(1))
    m2 = re.search(r"(?:vẫn\s+uống|thích\s+uống)\s+([^.,;!?]+)", sentence, flags=re.IGNORECASE)
    if m2:
        return _clean_extracted_value(m2.group(1))
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    folded = _fold(sentence)
    if any(q in folded for q in ("là gì", "hỏi lại về đồ uống và món ăn")):
        return None
    m = re.search(
        r"món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:là|:)\s+([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m:
        return _clean_extracted_value(m.group(1))
    m2 = re.search(r"ăn\s+([^.,;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", sentence, flags=re.IGNORECASE)
    if m2:
        return _clean_extracted_value(m2.group(1))
    return None


def _extract_pet(sentence: str) -> str | None:
    folded = _fold(sentence)
    if "nuôi con gì" in folded:
        return None
    m = re.search(
        r"(?:mình|tôi)\s+nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m:
        return _clean_extracted_value(m.group(1))
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts with confidence scores in [0.0, 1.0].

    Supports Bonus B1 (confidence threshold) while powering `extract_profile_updates`.
    """

    results: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            results["name"] = (name, _sentence_confidence(sentence))

        loc = _extract_location(sentence)
        if loc:
            val, is_corr = loc
            results["location"] = (val, _sentence_confidence(sentence, is_correction=is_corr))

        prof = _extract_profession(sentence)
        if prof:
            val, is_corr = prof
            results["profession"] = (val, _sentence_confidence(sentence, is_correction=is_corr))

        style = _extract_response_style(sentence)
        if style:
            conf = _sentence_confidence(sentence)
            if "response_style" in results:
                prev_val, prev_conf = results["response_style"]
                merged = ", ".join(dict.fromkeys([x.strip() for x in f"{prev_val}, {style}".split(",") if x.strip()]))
                results["response_style"] = (merged, max(prev_conf, conf))
            else:
                results["response_style"] = (style, conf)

        interests = _extract_interests(sentence)
        if interests:
            conf = _sentence_confidence(sentence)
            if "interests" in results:
                prev_val, prev_conf = results["interests"]
                merged = ", ".join(dict.fromkeys([x.strip() for x in f"{prev_val}, {interests}".split(",") if x.strip()]))
                results["interests"] = (merged, max(prev_conf, conf))
            else:
                results["interests"] = (interests, conf)

        drink = _extract_favorite_drink(sentence)
        if drink:
            results["favorite_drink"] = (drink, _sentence_confidence(sentence))

        food = _extract_favorite_food(sentence)
        if food:
            results["favorite_food"] = (food, _sentence_confidence(sentence))

        pet = _extract_pet(sentence)
        if pet:
            results["pet"] = (pet, _sentence_confidence(sentence))

    return results


def extract_profile_updates(message: str, min_confidence: float = 0.7) -> dict[str, str]:
    """Convert raw user text into stable profile facts passing `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, confidence) in scored.items()
        if confidence >= min_confidence
    }


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts.

    - Prioritizes stable facts extracted from earlier turns or prior summaries so repeated
      compaction never drops key user facts.
    - Compresses general turns into short snippets capped by `max_items` so summary stays
      much smaller than the replaced history.
    """

    if not messages:
        return ""

    preserved_facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for raw_line in content.splitlines():
                line = normalize_text(raw_line.lstrip("-• "))
                if not line:
                    continue
                m_fact = re.match(r"^\[Fact\]\s*([^:]+):\s*(.+)$", line)
                if m_fact:
                    preserved_facts[m_fact.group(1).strip()] = m_fact.group(2).strip()
                else:
                    key_fold = _fold(line)
                    if key_fold not in seen_snippets:
                        snippets.append(line)
                        seen_snippets.add(key_fold)
            continue

        if role == "user":
            updates = extract_profile_updates(content)
            for k, v in updates.items():
                label = PROFILE_FIELDS.get(k, k)
                preserved_facts[label] = v

        # Create a compact snippet for non-summary turns (prefer user messages)
        if role == "user":
            first_sentence = split_sentences(content)[0] if split_sentences(content) else content
            short = first_sentence[:90].rstrip()
            if len(first_sentence) > 90:
                short += "..."
            key_fold = _fold(short)
            if key_fold not in seen_snippets:
                snippets.append(short)
                seen_snippets.add(key_fold)

    lines: list[str] = []
    for label, value in preserved_facts.items():
        lines.append(f"- [Fact] {label}: {value}")

    remaining_slots = max(1, max_items - len(lines))
    for snippet in snippets[-remaining_slots:]:
        lines.append(f"- {snippet}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Per-thread compact memory manager keeping recent turns full and summarizing older ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._thread_tokens(thread_state) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            if older:
                to_summarize: list[dict[str, str]] = []
                existing_summary = str(thread_state["summary"])
                if existing_summary:
                    to_summarize.append({"role": "summary", "content": existing_summary})
                to_summarize.extend(older)
                thread_state["summary"] = summarize_messages(to_summarize)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        return {
            "messages": list(thread_state["messages"]),  # type: ignore[arg-type]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
