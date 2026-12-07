# Hướng dẫn làm LAB 21: LoRA SFT

## 1. Mục tiêu

Lab trả lời: **Model nhỏ sau khi fine-tune có đánh bại chính nó với prompt tốt nhất không, trên cùng tập dev?**

- Model mặc định: `Qwen/Qwen3-0.6B`.
- Contract train chính: **A - tool-call JSON**.
- Contract regression: **B - text-to-SQL**.
- Tiêu chí chính: `pass^k` và `token / task giải được`.
- Không dùng loss để chọn adapter; kết quả bước 3 mới quyết định adapter có làm việc tốt không.

Hai đường làm:

- **Đường LogiX**: dùng dữ liệu và benchmark có sẵn trong repo.
- **Đường tự do**: dùng dữ liệu/benchmark của nhóm; cùng các checkpoint và cùng quy tắc đo.

## 2. Chuẩn bị

Chạy trước buổi hoặc ngay khi bắt đầu:

```bash
git clone https://github.com/VinUni-AI20k/K5-L34-Track3-Day21-LoRA-SFT-Lab-Student.git
cd K5-L34-Track3-Day21-LoRA-SFT-Lab-Student
pip install -r requirements.txt
python -m pytest -q tests
```

Trên Colab:

1. Mở `notebooks/Lab21_colab.ipynb`.
2. Chọn runtime GPU T4.
3. Không commit `HF_TOKEN`, `.env`, notebook có token hoặc khoá API.

Trước khi làm nên điền `TEAM.md` và thống nhất repo theo đúng tên trong `SUBMISSION.md`.

## 3. Phân công tối ưu

Trong nhóm 1-3 người, chia rõ:

- 1 người chạy và hiểu CP1, kiểm tra mask.
- 1 người chạy smoke train rồi train CP2.
- 1 người chạy benchmark CP3.
- 1 người export GGUF CP4 hoặc hỗ trợ xử lý lỗi.

Mỗi người vẫn ghi phần làm và phần trăm đóng góp vào `TEAM.md`.

## 4. CP1 - Mask audit, 15 phút

Chạy:

```bash
python steps/1_mask_audit.py
python steps/1_mask_audit.py --mode everything
```

Kết quả cần có:

- `submission/mask_audit.md`
- `results/mask_audit.json`

Trong file nhận xét, ghi 3-5 câu nêu rõ:

- Chỉ decision cuối của mỗi dòng được tính loss.
- `<tool_response>` và tool result không được tính loss.
- Tool result là quan sát từ thế giới, tính loss trên đó sẽ dạy model tự bịa observation.
- Prompt inference phải là prefix của training text.
- `everything` thay đổi số token mang loss như thế nào.

Không để dòng `<!-- auto -->` còn lại.

Tự kiểm tra:

```bash
python verify.py
```

Cần có hai dòng PASS liên quan đến CP1.

## 5. CP2 - Data và LoRA train, 45 phút

Chạy smoke trước:

```bash
python steps/2_train.py --smoke
```

Sau đó train cấu hình chuẩn:

```bash
python steps/2_train.py
```

Cấu hình mặc định:

- LoRA rank `r=16`
- alpha `32`
- target: `all-linear`
- learning rate `2e-4`
- `1 epoch`
- pipeline lọc verdict PASS, khử trùng, một dòng cho mỗi decision.
- split train/dev theo `task_id`, không cho task dev vào train.

Kiểm tra thư mục adapter có `adapter_config.json`.

Không chọn adapter theo loss giảm. Loss chỉ cho biết pipeline đang train, không trả lời model có làm đúng task hay không.

Nếu hết GPU hoặc hết giờ:

1. Dùng adapter recorded của GV.
2. Gắn nhãn `recorded` khi chạy CP3.
3. Ghi rõ trong REPORT và `results/*.json`.

## 6. CP3 - So sánh công bằng, 25 phút

Chạy đầy đủ:

```bash
python steps/3_compare.py --adapter adapters/n21-lora
```

Nếu máy chậm:

```bash
python steps/3_compare.py --adapter adapters/n21-lora --limit 20
```

Nếu dùng adapter recorded:

```bash
python steps/3_compare.py --adapter <adapter-cua-GV> --label recorded
```

Cần so sánh:

- Base `zero` và `few` với 4 ví dụ few-shot.
- Chọn prompt base tốt nhất làm baseline.
- Adapted chạy prompt `zero`.
- Mỗi task chạy `k=3`.
- Base và adapted phải dùng cùng task IDs.
- Regression: base few-shot vs adapted few-shot trên contract SQL.

Thêm many-shot tùy chọn:

```bash
python steps/3_compare.py --adapter adapters/n21-lora --many
```

File kết quả:

- `results/base-*.json`
- `results/adapted-*.json`
- `results/compare.json`
- `results/summary.md`

`pass^k` là tỉ lệ task mà cả k lượt đều PASS.

`tokens_per_solved` là tổng token tiêu thụ của mọi lượt, kể cả lượt sai, chia cho số lượt/task thực sự PASS. Không phải trung bình token trên toàn bộ task.

Điền REPORT §3 bằng số trong `results/compare.json`, không tự viết số khác.

## 7. CP4 - Export GGUF và round-trip, 20 phút

Chạy:

```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30
```

Quy trình export:

1. Merge trọng số `W + alpha/r * BA`.
2. Chuyển model merged sang GGUF f16.
3. Quantize thành Q8_0 và Q4_K_M.
4. Chạy llama-server bằng pinned build llama.cpp.
5. Chấm lại dev slice trên GGUF.

Kết quả:

- `results/export.json`
- GGUF và adapter không commit; upload lên Hugging Face hoặc Google Drive.
- Ghi link mở được vào REPORT.

Thử bonus template:

```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30 --no-template-kwargs
```

Ghi lại điểm thay đổi và giải thích ảnh hưởng của chat template/thinking mode.

## 8. Đi theo đường tự do

Chọn đường tự do khi muốn dùng dữ liệu hoặc benchmark riêng. Định dạng dataset được hỗ trợ gồm:

- `messages`
- `prompt/completion/system`
- `instruction/input/output`

Benchmark dòng JSONL cần có ít nhất `id`, `prompt`, `reference` và có thể có `scorer`.

Các scorer có sẵn:

- `exact`
- `contains`
- `regex`
- `number`
- `choice`
- `json`
- `tool_call`
- `chrf`

Nếu chấm riêng, viết `score(item, reply)` trong file Python.

Chạy:

```bash
# Tách dataset thành train/dev theo group
python steps/1_mask_audit.py --data my.jsonl --split 0.15 --scorer json

# Kiểm tra overlap benchmark
python steps/1_mask_audit.py --data data/custom/train.jsonl --bench my_bench.py

# Train
python steps/2_train.py --data data/custom/train.jsonl --out adapters/my-lora

# So sánh
python steps/3_compare.py --adapter adapters/my-lora \
  --bench data/custom/dev.jsonl --scorer json

# Export
python steps/4_export.py --adapter adapters/my-lora \
  --bench data/custom/dev.jsonl --scorer json
```

Thêm `--model <HF-model-id>` khi đổi model.

Ví dụ nhanh có sẵn:

```bash
python examples/free/make_orders.py
python steps/1_mask_audit.py --data examples/free/orders.jsonl --split 0.15 --scorer json
python steps/2_train.py --data data/custom/train.jsonl --out adapters/my-lora
python steps/3_compare.py --adapter adapters/my-lora --bench data/custom/dev.jsonl --scorer json
python steps/4_export.py --adapter adapters/my-lora --bench data/custom/dev.jsonl --scorer json
```

Luật bắt buộc trên đường tự do:

- Đo held-out thật.
- Báo overlap exact/near/same_group.
- Base dùng prompt tốt nhất; adapted dùng zero-shot trên benchmark.
- Hai bên dùng cùng item và cùng k.
- Regression vẫn đo thứ không train, mặc định là LogiX SQL.
- Nếu dùng `--regress none`, giải thích vì sao trong REPORT.

Điền `submission/DATA_CARD.md` với nguồn, license, cách làm sạch, benchmark, scorer và scorer có thể sai ở đâu.

## 9. Viết báo cáo

Mở `submission/REPORT.md` và điền đủ các mục:

1. Mask audit.
2. Train config, số row, thời gian.
3. Bảng base/adapted và regression.
4. So sánh trước/sau GGUF.
5. Giới hạn phép đo.
6. Link adapter/GGUF.
7. Dòng `Công cụ AI đã dùng`.

Tất cả số trong REPORT phải khớp `results/`.

Nhận xét và kết luận là hiểu biết của nhóm, không phải do AI viết thay. Có thể dùng AI để hỗ trợ code và debug, nhưng không được để AI tạo số liệu.

## 10. Kiểm tra trước khi nộp

Chạy:

```bash
python verify.py
git status
```

Kiểm tra checklist:

- `python verify.py` không còn dòng `FAIL`.
- `submission/mask_audit.md` có 3-5 câu nhận xét và đã xoá `<!-- auto -->`.
- `submission/REPORT.md` không còn ô `[điền …]`.
- Hai pass^k trong REPORT khớp `results/compare.json`.
- Mọi run ghi đúng `live` hoặc `recorded`.
- `results/export.json` có ít nhất 2 file GGUF/model.
- Adapter và GGUF đã upload; link trong REPORT mở được.
- `TEAM.md` đủ thành viên, MSSV, vai trò và đóng góp.
- `submission/DATA_CARD.md` đã điền nếu đi đường tự do.
- Repo public hoặc đã mời GV/TA.
- Mỗi thành viên nộp link repo lên LMS.

Thứ cần nộp:

```text
submission/mask_audit.md
submission/REPORT.md
submission/DATA_CARD.md          # chỉ đường tự do
results/mask_audit.json
results/base-*.json
results/adapted-*.json
results/compare.json
results/summary.md
results/export.json
results/free_check.json          # chỉ đường tự do
TEAM.md
```

Không commit adapter/GGUF quá nặng. Link adapter/GGUF đặt trong REPORT.

## 11. Lỗi thường gặp

- Không có GPU: dùng adapter recorded và gắn nhãn đúng.
- Loss không giảm: vẫn cần chạy bước 3; loss không chứng minh task pass.
- Base adapted dùng khác task IDs hoặc khác `k`: kết quả không công bằng.
- Tool result được tính loss: mask audit không hợp lệ.
- Train chạm task dev: split bị sai hoặc pool bị trộn.
- GGUF đạt điểm khác model HF: kiểm tra chat template và port; thử `--no-template-kwargs`.
- `verify.py` báo report còn ô trống: thay toàn bộ `[điền ...]` bằng nội dung thật.
- REPORT chứa số không khớp JSON: sửa theo `results/`.
- Đường tự do có overlap: ghi rõ exact/near/group hoặc loại overlap khỏi benchmark trước khi chạy.

## 12. Thời gian gợi ý

| Thời gian | Việc |
|---|---|
| Trước lab | Cài deps, chạy test, điền TEAM |
| 11:00-11:15 | CP1 |
| 11:15-12:00 | CP2 |
| 12:00-12:25 | CP3 |
| 12:25-12:45 | CP4 |
| 12:45-13:00 | Commit bản đầu, chạy verify |
| Trước 23:59 | Hoàn thiện REPORT, link, LMS |

## 13. Ghi chú khi chạy trên laptop Windows (RTX 2050 4 GB)

Không bắt buộc Kaggle/Colab: lab chạy được trên máy local, chỉ chậm hơn T4.

- Đặt biến môi trường trước mọi lệnh (Git Bash):
  ```bash
  export PYTHONIOENCODING=utf-8 USE_HUB_KERNELS=NO PYTHONUNBUFFERED=1
  ```
  `USE_HUB_KERNELS=NO` là bắt buộc: transformers 5.26 tự tải kernel `liger-kernels` từ Hub, kernel đó cần `triton` (không có trên Windows) nên train bị dừng.
- GPU 4 GB: smoke (`--batch 1`) chạy được, nhưng train full bị **CUDA out of memory** (dòng dài ~1500 token) → dùng Kaggle (mục 14).
- CP3 trên máy chậm: dùng `--limit 20` (README cho phép), ghi rõ trong REPORT §5.
- CP4: script chỉ tự tải llama.cpp trên Linux. Trên Windows tải `llama-b12977-bin-win-cpu-x64.zip` từ release b12977 của ggml-org/llama.cpp, giải nén vào `.llama-bin/`, rồi:
  ```bash
  export PATH="$PWD/.llama-bin:$PATH"
  python steps/4_export.py --adapter adapters/n21-lora --limit 30
  ```

## 14. Chạy trên Kaggle (khuyến nghị cho máy yếu)

1. Kaggle → **Create → New Notebook** → **File → Import Notebook** → chọn `notebooks/Lab21_kaggle.ipynb`.
2. Panel phải **Settings**: Accelerator = **GPU T4 x2** (hoặc P100), **Internet = On** (tài khoản phải xác minh số điện thoại).
3. **Run All**. Notebook tự: clone repo khoá → cài deps → CP1 → CP2 (smoke + full) → CP3 → CP4 → `verify.py` → nén kết quả.
   Notebook đặt `CUDA_VISIBLE_DEVICES=0` (1 GPU, giữ đúng effective batch 8) và `USE_HUB_KERNELS=NO`.
4. Khi xong, panel **Output** (`/kaggle/working`) có:
   - `lab21_results.zip` → giải nén vào repo local (đè `results/`, `submission/`), rồi viết nhận xét, điền REPORT, commit.
   - `lab21_adapter.zip` và `lab21/out/*.gguf` → upload lên Hugging Face/Drive, dán link vào REPORT (không commit).
5. Session Kaggle giới hạn 12h, quota GPU ~30h/tuần. Tắt session khi xong để không tốn quota.
6. Dùng "Save Version → Save & Run All (Commit)" nếu muốn chạy nền mà không cần mở tab trình duyệt.
