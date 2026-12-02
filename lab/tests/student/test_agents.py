from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates_with_confidence


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig with low compaction threshold for fast testing."""

    base = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence edit, user isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")

    # Reading an unseen user returns empty string and 0 bytes
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    # Write and verify persistence + byte size
    initial = "# Profile\n- Location: Cần Thơ\n- Note: Cần Thơ đẹp\n"
    written_path = store.write_text("alice", initial)
    assert written_path == store.path_for("alice")
    assert store.read_text("alice") == initial
    assert store.file_size("alice") == len(initial.encode("utf-8"))

    # Edit replaces only the first occurrence
    assert store.edit_text("alice", "Cần Thơ", "Đà Lạt") is True
    updated = store.read_text("alice")
    assert updated.count("Đà Lạt") == 1
    assert updated.count("Cần Thơ") == 1
    assert store.edit_text("alice", "không tồn tại", "Huế") is False

    # User isolation
    store.write_text("bob", "# Profile\n- Location: Hải Phòng\n")
    assert "Hải Phòng" not in store.read_text("alice")
    assert "Đà Lạt" not in store.read_text("bob")

    # Path traversal blocked
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, and preserve early facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread_long", "user", "Mình tên là Minh Phụng. Mình sống ở Cần Thơ.")
    for idx in range(12):
        manager.append(
            "thread_long",
            "user",
            f"Đây là nội dung thảo luận kỹ thuật dài về kiến trúc hệ thống bộ nhớ cho agent lần {idx}. " * 4,
        )
    manager.append("thread_long", "user", "Tin nhắn gần nhất 1")
    manager.append("thread_long", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh phụng" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]

    # Separate thread remains untouched
    manager.append("thread_short", "user", "Xin chào ngắn gọn")
    assert manager.compaction_count("thread_short") == 0
    assert len(manager.context("thread_short")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across sessions & restarts while Baseline forgets across threads."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Phụng. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("u1", "session_1", intro)
    advanced.reply("u1", "session_1", intro)

    # Baseline remembers within same thread, forgets in fresh thread
    same_thread_base = _norm(baseline.reply("u1", "session_1", "Mình tên gì?")["response"])
    fresh_thread_base = _norm(baseline.reply("u1", "session_2", "Mình tên gì và ở đâu?")["response"])
    assert "minh phụng" in same_thread_base
    assert "minh phụng" not in fresh_thread_base
    assert "cần thơ" not in fresh_thread_base
    assert baseline.memory_file_size("u1") == 0

    # Advanced persists to disk and recalls even after a fresh instance restart
    assert advanced.memory_file_size("u1") > 0
    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    fresh_thread_adv = _norm(
        restarted_advanced.reply("u1", "session_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"]
    )
    assert "minh phụng" in fresh_thread_adv
    assert "cần thơ" in fresh_thread_adv
    assert "data engineer" in fresh_thread_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes significantly fewer prompt tokens than Baseline on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for i in range(28):
        turn = (
            f"Lượt thảo luận số {i}: phân tích trade-off giữa chi phí prompt tokens và độ chính xác "
            "khi lưu trữ bộ nhớ dài hạn cho AI agent trong môi trường thực tế. "
        ) * 5
        baseline.reply("u_stress", "long_thread", turn)
        advanced.reply("u_stress", "long_thread", turn)

    assert baseline.compaction_count("long_thread") == 0
    assert advanced.compaction_count("long_thread") > 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_out_of_dataset_correction_noise_and_isolation(tmp_path: Path) -> None:
    """Extra test outside dataset: unseen entities, corrections, noise filtering, and user isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_alpha", "t1", "Mình tên là Thảo Vy. Mình sống ở Hải Phòng và làm QA engineer.")
    agent.reply("u_alpha", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Đà Lạt.")
    agent.reply("u_alpha", "t1", "Singapore chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_alpha", "t1", "Mình không còn làm QA engineer nữa, giờ chuyển sang AI researcher.")
    agent.reply("u_alpha", "t1", "CEO chỉ là câu đùa, nghề của mình vẫn là AI researcher.")
    agent.reply("u_alpha", "t2", "Mình có sống ở Hải Phòng không?")

    agent.reply("u_beta", "t1", "Mình tên là Quốc Bảo. Mình sống ở Vũng Tàu.")

    ans_alpha = _norm(agent.reply("u_alpha", "t_fresh", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "thảo vy" in ans_alpha
    assert "đà lạt" in ans_alpha
    assert "ai researcher" in ans_alpha
    assert "hải phòng" not in ans_alpha
    assert "singapore" not in ans_alpha
    assert "qa engineer" not in ans_alpha
    assert "ceo" not in ans_alpha
    assert "quốc bảo" not in ans_alpha


def test_bonus_b1_confidence_threshold_filters_uncertain_facts(tmp_path: Path) -> None:
    """Bonus B1: verify confidence_threshold blocks hedged/low-confidence facts while keeping certain ones."""

    uncertain_msg = "Hình như mình đang sống ở Đà Lạt. Có thể mình đang làm data scientist."
    certain_msg = "Mình đang sống ở Nha Trang. Nghề hiện tại là backend engineer."

    scored_low = extract_profile_updates_with_confidence(uncertain_msg)
    assert scored_low["location"][1] < 0.7
    assert scored_low["profession"][1] < 0.7

    # Strict config (default threshold = 0.7): uncertain facts are NOT persisted
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u_conf", "t1", uncertain_msg)
    assert strict_agent.memory_file_size("u_conf") == 0

    # High-confidence facts ARE persisted under threshold = 0.7
    strict_agent.reply("u_conf", "t1", certain_msg)
    strict_ans = _norm(strict_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "nha trang" in strict_ans and "backend engineer" in strict_ans
    assert "đà lạt" not in strict_ans and "data scientist" not in strict_ans

    # Permissive config (threshold = 0.4): uncertain facts ARE persisted (before/after contrast)
    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.4)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)
    permissive_agent.reply("u_conf", "t1", uncertain_msg)
    perm_ans = _norm(permissive_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "đà lạt" in perm_ans and "data scientist" in perm_ans


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: verify deterministic decay drops stale low-mention facts while protecting core/reinforced facts."""

    store = UserProfileStore(tmp_path / "profiles")
    # Turn 1: write name (protected), location, and favorite_drink
    store.upsert_facts("u_decay", {"name": "Minh Phụng", "location": "Huế", "favorite_drink": "trà đào"}, turn_index=1)
    # Reinforce location at turns 5 and 10 (3 total mentions)
    store.upsert_facts("u_decay", {"location": "Huế"}, turn_index=5)
    store.upsert_facts("u_decay", {"location": "Huế"}, turn_index=10)
    size_before = store.file_size("u_decay")

    # At turn 25 with max_stale_turns=15:
    # - favorite_drink: age=24 > 15, mentions=1 < 3 -> DECAYED
    # - name: protected key -> KEPT
    # - location: mentions=3 >= 3 -> KEPT
    decayed_keys = store.apply_decay(
        "u_decay",
        current_turn=25,
        max_stale_turns=15,
        min_mentions_to_protect=3,
    )
    assert decayed_keys == ["favorite_drink"]

    remaining = store.read_facts("u_decay")
    assert remaining["name"] == "Minh Phụng"
    assert remaining["location"] == "Huế"
    assert "favorite_drink" not in remaining
    assert store.file_size("u_decay") < size_before
