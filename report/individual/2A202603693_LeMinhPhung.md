# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## 1. Thông tin và cách tái hiện

- **Họ và tên:** Lê Minh Phụng
- **MSSV:** 2A202603693
- **Link repo:** `https://github.com/okuminhphen/K5-L3A-Track3-Day18-LeMinhPhung-2A202603693-MemorySystems4Agent`
- **Commit gốc trước khi làm bài:** `fab9df1` *(cập nhật hash commit nộp bài mới nhất sau khi `git commit` và `git push`)*
- **Môi trường thực tế:** Python `3.12.2`, Windows (PowerShell)
- **Lệnh cài đặt và kiểm chứng từ root repo:**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## 2. Thiết kế CP1–CP3

### 2.1. Kiến trúc 3 lớp bộ nhớ

| Lớp bộ nhớ | Thành phần triển khai | Vai trò | Phạm vi tồn tại |
|---|---|---|---|
| **Short-term (Within-session)** | `BaselineAgent.sessions` / `CompactMemoryManager` (`recent messages`) | Giữ nguyên văn các lượt gần nhất để trả lời follow-up tự nhiên | Trong 1 `thread_id` (RAM) |
| **Persistent Profile (`User.md`)** | `UserProfileStore` trong `lab/src/memory_store.py` | Lưu hồ sơ ổn định theo từng `user_id` dạng Markdown xuống đĩa | Xuyên suốt nhiều phiên và qua lần khởi tạo instance mới |
| **Compact Memory** | `CompactMemoryManager` + `summarize_messages` trong `lab/src/memory_store.py` | Khi tổng token của thread vượt `compact_threshold_tokens`, nén tin nhắn cũ thành `summary` và giữ lại `compact_keep_messages` lượt gần nhất | Theo từng thread dài |

### 2.2. Token estimator dùng chung (`estimate_tokens`)

- Triển khai tại `lab/src/memory_store.py::estimate_tokens(text)`: chuẩn hóa chuỗi bằng `vi_text.normalize_text`, trả `0` nếu rỗng/chỉ có khoảng trắng, ngược lại trả `max(1, math.ceil(len(cleaned) / 4))`.
- Dùng nhất quán ở cả `BaselineAgent`, `AdvancedAgent`, `CompactMemoryManager` và `benchmark.py` để phép so sánh token giữa hai agent công bằng.

### 2.3. Hồ sơ `User.md` và bảo vệ đường dẫn (`UserProfileStore`)

- **Cấu trúc file:** lưu dưới `<state_dir>/profiles/<safe_user_id>/User.md`, ghi bằng UTF-8 với `newline="\n"` để `file_size()` nhất quán byte-for-byte giữa Windows và Linux.
- **Bảo vệ đường dẫn (`_sanitize_user_id` + `path_for`):** từ chối bằng `ValueError` với `user_id` rỗng hoặc chứa ký tự nguy hiểm (`..`, `/`, `\`, `:`, `\x00`); với ký tự đặc biệt khác, chuẩn hóa slug kèm 10 ký tự SHA-256 của `user_id` gốc để hai user hợp lệ khác nhau không bao giờ đụng cùng file; kiểm tra lần cuối bằng `candidate.resolve().is_relative_to(root_dir.resolve())`.
- **CRUD:** `read_text` trả `""` nếu user chưa có file; `write_text` tạo thư mục và ghi file; `edit_text` thay **đúng 1 lần** xuất hiện đầu tiên (`str.replace(..., 1)`) và trả `bool`; `upsert_facts` gộp và cập nhật fact có cấu trúc theo `PROFILE_FIELDS`.

### 2.4. Trích xuất fact, xử lý correction và lọc nhiễu

- Triển khai tại `extract_profile_updates_with_confidence` và `extract_profile_updates` (`lab/src/memory_store.py`):
  1. Tách câu bằng `vi_text.split_sentences`, loại bỏ câu hỏi (`_is_question`: dấu `?` và các câu yêu cầu nhắc lại/tóm tắt).
  2. **Correction nơi ở (`_extract_location`):** ưu tiên mẫu `từ <cũ> sang <mới>`; tách vế khẳng định khỏi vế phủ định (`nhưng thực ra`, `chứ không`, `không còn ở`, `dù trước đó`), chỉ lấy địa danh (qua `vi_text.find_known_locations`) thuộc vế hiện tại.
  3. **Correction nghề nghiệp (`_extract_profession`):** xử lý mẫu `không còn làm <cũ> ... chuyển sang <mới>` và `làm <mới> chứ không còn là <cũ>`; dùng negative lookahead `(?!nghiệp\b|cũ\b|mới\b|hiện\b)` để tránh bắt nhầm cụm `"nghề nghiệp hiện tại"`.
  4. **Lọc nhiễu:** bỏ qua các mệnh đề có dấu hiệu nơi đi họp/công tác (`đi họp`, `bay ra họp`, `không sống ở đó`, `ví dụ cũ`) và câu đùa (`câu đùa`, `đùa với`), đồng thời vẫn giữ fact thật nếu cùng câu có vế khẳng định lại (`"nghề của mình vẫn là ..."`).
  5. Khi `upsert_facts` ghi fact mới cho cùng key (`location`, `profession`, ...), giá trị mới ghi đè hoàn toàn giá trị cũ trong `User.md`, đảm bảo câu trả lời recall không chứa cả fact cũ lẫn fact mới.

### 2.5. Tách biệt user và thread, quy trình xử lý của hai agent

- **`BaselineAgent` (`lab/src/agent_baseline.py`):** chỉ lưu `SessionState` trong RAM theo `thread_id`, không tạo `User.md` (`memory_file_size == 0`, `compaction_count == 0`). Cùng thread thì nhớ, thread mới thì quên.
- **`AdvancedAgent` (`lab/src/agent_advanced.py`):** tách khóa thread nội bộ theo `f"{user_id}::{thread_id}"` (`_scope_thread`) để hai user dù dùng trùng `thread_id` cũng không lẫn lịch sử hay summary. Mỗi lượt thực hiện đúng luồng: trích fact (lọc theo `confidence_threshold`) → `upsert_facts` xuống `User.md` → `compact_memory.append` (user) → ước lượng prompt (`_estimate_prompt_context_tokens` gồm `User.md` + `summary` + `recent messages`) → sinh câu trả lời đọc trực tiếp từ `User.md` → `compact_memory.append` (assistant) → cập nhật `thread_tokens` và `thread_prompt_tokens`.

---

## 3. Hai bảng benchmark CP4

Kết quả chạy thực tế từ `python lab/src/benchmark.py` (lưu nguyên văn tại `lab/results/benchmark.txt`):

### 3.1. Standard Benchmark
Dataset: `lab/raw-data/conversations.json` (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3486 | 15729 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3411 | 35167 | 1.00 | 5.00 | 865 | 0 |

### 3.2. Long-Context Stress Benchmark
Dataset: `lab/raw-data/advanced_long_context.json` (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2717 | 22515 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2727 | 10436 | 1.00 | 5.00 | 551 | 15 |

### 3.3. Định nghĩa phép đo và tính lặp lại

- **Cross-session recall (`recall_points`):** chuẩn hóa cả câu trả lời và từng chuỗi trong `expected_contains` bằng `unicodedata.normalize("NFC", text).casefold()`. Khớp đủ toàn bộ = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang 0–5):**
  - Chuỗi rỗng → `0.0`.
  - Độ phủ thông tin (0–3.5): `3.5 * recall_points(answer, expected)`.
  - Độ gọn và rõ (0.5–1.0): `1.0` nếu độ dài nằm trong `[10, 400]` ký tự, ngược lại `0.5`.
  - Độ tin cậy / trung thực khi không biết (0–0.5): `0.5` nếu `recall > 0` hoặc câu trả lời thừa nhận chưa có thông tin (`"chưa có thông tin"`, `"không biết"`), ngược lại `0.0`.
  - *Lưu ý:* đây là heuristic dựa trên chuỗi cho chế độ offline, **không phải** đánh giá ngữ nghĩa của LLM thật.
- **Giao thức benchmark (`run_agent_benchmark`, `_run_suite`):**
  - Mỗi suite dùng `tempfile.TemporaryDirectory` kết hợp `dataclasses.replace(config, state_dir=...)` để cô lập state sạch và tự dọn sau khi chạy.
  - Sau mỗi conversation (nạp các `turns` vào training thread riêng), hỏi ngay từng câu trong `recall_questions`, mỗi câu trên một **thread mới riêng biệt** (`{conv_id}-recall-{conv_idx}-{q_idx}`). Agent không bao giờ nhận `expected_contains`.
  - `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng tổng trên **toàn bộ** training threads và recall threads. `Memory growth (bytes)` = tổng kích thước `User.md` sau trừ trước trên toàn bộ user của suite.
- **Đối chiếu 2 lần chạy liên tiếp:** chạy `python lab/src/benchmark.py` hai lần độc lập cho kết quả **trùng khớp 100% từng byte** (tất cả 6 chỉ số ở cả 2 bảng đều giữ nguyên).

---

## 4. Phân tích và test CP5

### 4.1. Phân tích hành vi và đánh đổi (Trade-offs)

1. **Recall xuyên phiên và sau khi khởi tạo lại instance:**
   - Baseline chỉ giữ lịch sử theo `thread_id` trên RAM nên khi sang thread mới ở cả Standard lẫn Stress đều đạt Cross-session recall = `0.00`.
   - Advanced ghi fact ổn định xuống `User.md` và đọc trực tiếp từ đĩa ở mỗi lượt recall, nên dù sang thread mới hay tạo lại instance `AdvancedAgent` mới vẫn đạt Cross-session recall = `1.00`.
2. **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard)?**
   - Trong Standard, mỗi conversation chỉ dài ~10 lượt ngắn nên tổng context của từng thread chưa chạm ngưỡng `compact_threshold_tokens = 600` → `Compactions = 0`.
   - Ở mọi lượt (101 lượt training + 14 lượt recall), Advanced đều nạp thêm nội dung `User.md` (lên tới 865 bytes) vào prompt, làm `Prompt tokens processed` tăng lên `35,167` so với `15,729` của Baseline (~2.24×). Đây là **chi phí cố định (profile overhead)** phải trả để đổi lấy khả năng nhớ xuyên phiên từ `0.00` lên `1.00`.
3. **Compact memory thay đổi prompt load thế nào ở hội thoại dài (Stress)?**
   - Ở Stress (16 lượt rất dài trong cùng 1 thread), lịch sử thô của Baseline phình tuyến tính khiến tổng `Prompt tokens processed` tăng lên `22,515` (mỗi lượt sau phải gửi lại toàn bộ các lượt trước).
   - Advanced kích hoạt **15 lần compaction**, nén các lượt cũ vào `summary` ngắn gọn (vẫn giữ các `[Fact]` ưu tiên) và chỉ mang `keep_messages = 4` tin nhắn gần nhất + `User.md`. Nhờ đó `Prompt tokens processed` giảm xuống còn `10,436` — **tiết kiệm 53.6%** lượng ngữ cảnh phải xử lý mà vẫn giữ nguyên Cross-session recall = `1.00`.
4. **Memory growth, rủi ro fact sai, mất thông tin khi compact và giới hạn offline:**
   - **Memory growth:** `User.md` tăng lên `865` bytes (Standard) và `551` bytes (Stress). Với người dùng lâu dài, nếu lưu không chọn lọc (không gộp/không decay), file sẽ phình to và làm tăng chi phí prompt ở mọi phiên sau.
   - **Rủi ro fact sai:** extraction dựa trên rule có thể lưu nhầm nếu người dùng diễn đạt ẩn dụ, mỉa mai hoặc đảo ngữ chưa có trong mẫu; một khi fact sai đã ghi vào `User.md`, nó sẽ bị bơm lặp lại vào mọi phiên sau.
   - **Rủi ro summary mất thông tin:** nén lịch sử dài thành các snippet ngắn giúp giảm token nhưng có thể làm rơi các chi tiết tinh tế hoặc lập luận trung gian (abstraction) nếu không nằm trong tập fact ưu tiên.
   - **Giới hạn của so khớp chuỗi (`expected_contains`):** chỉ kiểm tra chuỗi kỳ vọng có xuất hiện hay không; nếu agent trả lời cẩu thả kiểu liệt kê cả giá trị cũ lẫn mới thì vẫn có thể qua bài so khớp dương tính. Vì vậy các bài test correction cần kiểm tra thêm điều kiện phủ định (`old_value not in answer`).

### 4.2. Kiểm thử cá nhân và lỗi thực tế đã phát hiện

- **Bằng chứng test:**
  - Autograder core (`lab/results/pytest-core.txt`): **27 passed**.
  - Student tests (`lab/results/pytest-student.txt`): **7 passed** (4 test bắt buộc + 1 test ngoài dataset + 2 test bonus B1/B2).
  - Toàn bộ suite (`python lab/tools/test_lab.py -q`): **54 passed**, `check_frozen.py` báo `FROZEN OK: 39/39 protected files match`.
- **Các test trong `lab/tests/student/test_agents.py`:**
  1. `test_user_markdown_read_write_edit`: kiểm tra CRUD `User.md`, `edit_text` chỉ thay 1 lần, kích thước byte UTF-8, tách biệt 2 user và chặn path traversal `../../etc/passwd`.
  2. `test_compact_trigger`: kiểm tra kích hoạt compaction ≥ 2 lần, giữ đúng recent messages, bảo toàn fact sớm (`Minh Phụng`) trong summary, và cô lập thread khác.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ cùng thread/quên thread mới, còn Advanced nhớ sau khi khởi tạo lại instance mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh trực tiếp `prompt_token_usage` giữa Baseline và Advanced trên thread 28 lượt dài.
  5. `test_out_of_dataset_correction_noise_and_isolation`: ca hoàn toàn ngoài dataset (user `u_alpha`/`u_beta`, thành phố `Hải Phòng` → `Đà Lạt`, nhiễu `Singapore`, nghề `QA engineer` → `AI researcher`, câu đùa `CEO`).
  6. `test_bonus_b1_confidence_threshold_filters_uncertain_facts` & `test_bonus_b2_controlled_memory_decay`: kiểm chứng đối chứng cho Bonus B1 và B2.
- **Lỗi thực tế đã tìm được và cách khắc phục:**
  1. *Lỗi lọc câu hỏi chạm vào câu đính chính:* ban đầu `_extract_location` chặn mọi câu chứa `"còn ở "`, vô tình loại luôn câu đính chính `"Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế."` làm fail `test_correction_questions_and_noise`. Đã sửa thành regex `\bcòn\s+ở\s+.+\s+không\b` để chỉ chặn câu hỏi thật.
  2. *Lỗi regex bắt nhầm cụm `"nghề nghiệp"` và CRLF trên Windows:* mẫu `\bnghề\s+` ban đầu khớp nhầm `"nghề nghiệp hiện tại"` thành tên nghề; đồng thời `Path.write_text` trên Windows ghi `\r\n` làm lệch `file_size()` 3 bytes so với UTF-8 `\n`. Đã thêm negative lookahead `(?!nghiệp\b|cũ\b|mới\b|hiện\b)` và đặt `newline="\n"` trong `UserProfileStore.write_text`, sau đó toàn bộ 54/54 test pass và recall benchmark đạt `1.00`.

---

## 5. Bonus và tự đánh giá

### 5.1. Phần bonus đã thực hiện

- **B1 — Confidence threshold có tác dụng (+3):**
  - `extract_profile_updates_with_confidence` gán điểm tin cậy cho từng fact (`0.95` cho đính chính rõ ràng, `0.90` cho khẳng định trực tiếp, `0.45` cho câu suy đoán/lưỡng lự như `"hình như"`, `"có thể"`, `"chắc là"`, `"đang cân nhắc"`).
  - `AdvancedAgent` truyền `min_confidence=self.config.confidence_threshold` (mặc định `0.7`).
  - **Đối chứng (`test_bonus_b1_confidence_threshold_filters_uncertain_facts`):** với cùng câu `"Hình như mình đang sống ở Đà Lạt. Có thể mình đang làm data scientist."`, ở ngưỡng `0.7` agent **không ghi** vào `User.md` (`file_size == 0`), còn khi hạ ngưỡng xuống `0.4` agent **có ghi** và recall được cả hai fact. Giúp giảm ô nhiễm hồ sơ bởi suy đoán tạm thời, nhưng có rủi ro bỏ sót nếu người dùng có thói quen nói khiêm tốn/rào trước.
- **B2 — Memory decay có kiểm soát (+3):**
  - `UserProfileStore.upsert_facts` ghi nhận metadata lượt cuối (`turn`) và số lần nhắc (`mentions`) theo dạng HTML comment ẩn trong `User.md`.
  - `UserProfileStore.apply_decay(user_id, current_turn, max_stale_turns, min_mentions_to_protect, protected_keys=("name",))` loại bỏ các fact đã quá hạn và ít được nhắc lại, nhưng vẫn bảo vệ thông tin cốt lõi (`name`) và các fact được củng cố nhiều lần.
  - **Đối chứng (`test_bonus_b2_controlled_memory_decay`):** sau 25 lượt (`max_stale_turns=15`), `favorite_drink` (chỉ nhắc 1 lần ở lượt 1) bị xóa giúp giảm kích thước `User.md`, trong khi `name` (protected) và `location` (nhắc 3 lần) được giữ lại. **Nguy cơ:** nếu một fact ổn định nhưng ít được nhắc lại (ví dụ dị ứng thực phẩm hay sở thích cũ nhưng vẫn đúng) không nằm trong `protected_keys`, decay có thể làm agent quên sai lúc.
- **B3 — Live mode:** không thực hiện (giữ toàn bộ bài chạy 100% offline, không yêu cầu API key).

### 5.2. Tự đánh giá theo Rubric

| Hạng mục | Nội dung | Tự chấm | Ghi chú bằng chứng |
|---|---|---:|---|
| C1 | Estimator dùng chung, ổn định | 5/5 | `estimate_tokens`, `cp1` pass |
| C2 | CRUD hồ sơ và bảo vệ đường dẫn | 10/10 | `UserProfileStore`, test CRUD/isolation/path pass |
| C3 | Compact có tác dụng | 15/15 | `CompactMemoryManager`, `summarize_messages`, Stress giảm 53.6% prompt |
| C4 | Baseline và counter | 10/10 | `BaselineAgent`, `cp2` pass |
| C5 | Persistent recall | 15/15 | `AdvancedAgent`, recall qua instance mới, `cp3` pass |
| C6 | Correction, nhiễu, tách user | 10/10 | Test autograder + test ngoài dataset pass |
| C7 | Định nghĩa chỉ số | 10/10 | Đủ 6 cột, NFC+casefold, công thức quality rõ ràng |
| C8 | Giao thức benchmark | 10/10 | Spy test pass, 2 lần chạy lặp lại 100% |
| C9 | Test cá nhân | 5/5 | 4 test cốt lõi + 3 test mở rộng pass |
| C10 | Báo cáo và bằng chứng | 10/10 | Đúng tên file, đủ 2 bảng, log thật, phân tích đầy đủ |
| **Tổng bắt buộc** | | **100/100** | |
| B1 | Confidence threshold | +3/3 | Có đối chứng `0.7` vs `0.4` trong `test_agents.py` |
| B2 | Controlled memory decay | +3/3 | Có test xác định `apply_decay` và phân tích rủi ro |
| B3 | Live mode | 0/4 | Không thực hiện |
| **Tổng bonus** | | **+6/10** | *(tính riêng, không cộng bù phần bắt buộc)* |

---

## 6. AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Antigravity (Google DeepMind) hỗ trợ đọc hiểu cấu trúc repo, thiết kế cấu trúc module `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, viết test bổ sung và kiểm tra lỗi regex/encoding. Mọi kết quả test và benchmark đều được chạy trực tiếp trên mã nguồn đã nộp và kiểm chứng lặp lại bằng `pytest`, `benchmark.py` và `check_frozen.py`.
- **Tài liệu tham khảo:** tài liệu hướng dẫn trong repo (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/RULES.md`, `docs/SUBMISSION.md`) và tài liệu chuẩn Python (`pathlib`, `unicodedata`, `tempfile`, `dataclasses`, `re`).
- **Khó khăn và quyết định thiết kế có thể tự giải thích:**
  - Khó khăn lớn nhất là xử lý tiếng Việt có câu đính chính nhiều vế (vừa nhắc fact cũ vừa nêu fact mới trong cùng một câu) mà không hardcode theo dataset. Quyết định tách mệnh đề khẳng định/phủ định trước khi gọi `find_known_locations` và dùng negative lookahead cho nghề nghiệp giúp xử lý tổng quát cả dữ liệu ngoài dataset.
  - Khó khăn thứ hai là giữ sự cân bằng trong `summarize_messages`: vừa đủ ngắn để giảm mạnh prompt tokens ở hội thoại dài, vừa không đánh rơi fact sớm sau nhiều lần nén liên tiếp — giải quyết bằng cách tách dòng `[Fact]` ưu tiên khỏi các snippet hội thoại xoay vòng.
