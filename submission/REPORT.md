# LAB 21 · Báo cáo (1 trang)

Nhóm: Trần Minh Đức (cá nhân) · Máy: Kaggle GPU T4 (train: 1 × T4; eval CP3: 2 × T4 chạy song song) · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-TranMinhDuc-2A202603977-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://www.kaggle.com/datasets/tranminhduc230204/lab21-qwen3-lora-gguf (Kaggle Dataset public: `lab21_adapter/adapters/n21-lora/`, `n21-Q4_K_M.gguf`) · Công cụ AI đã dùng: Claude Code (dựng notebook Kaggle, chạy lệnh, gỡ lỗi OOM, soạn nháp báo cáo; số liệu lấy từ `results/`)

## 1 · Mask audit
Ở mode `decision` chỉ 37 / 1194 token (3.1%) của dòng mẫu A-0002 mang loss: đúng một khối `<tool_call>…</tool_call><|im_end|>` là quyết định cuối. System prompt, câu hỏi user, các lượt assistant trước và mọi `<tool_response>` đều bị loại. Tool result là dữ liệu do môi trường trả về, không phải lời của model; nếu tính loss (mode `everything`: 1194 / 1194 token, `tool results supervised = True`) model sẽ học cách tự bịa observation. Prompt lúc inference là prefix của text lúc train (`True`).

## 2 · Train
Config: r = 16, α = 32, target = all-linear, lr = 2e-4 (cosine, warmup 10), 1 epoch, effective batch 8 (batch 2 × accum 4), fp16 trên T4, max_length 1536, seed 21 · rows: 1040 (1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng → 1040 dòng quyết định; 3.08% token mang loss; 10,092,544 tham số train = 1.67%) · thời gian: 14.8 phút (130 step).
Loss giảm từ 0.6461 (step 5) xuống 0.0044 (step 130). Loss chỉ đo khả năng chép lại khối tool-call trên dữ liệu train; nó không cho biết model có gọi tool đúng trên task dev chưa thấy hay không, nên không dùng loss để kết luận mà dùng bước 3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 task dev mỗi contract, cùng task IDs cho base và adapted (`verify.py`: PASS), temperature 0.7.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 (0.2667) | 13283 |
| adapted | zero | 1.00 (1.0) | 3396 |
| regression: contract còn lại | base → adapted | 0.17 → 0.25 (0.1667 → 0.25) | |

Base zero-shot chỉ đạt pass^k 0.07 (0.0667); few-shot (4 ví dụ) nâng lên 0.27 nhưng tốn 1920 token prompt mỗi call.
Kết luận: trên contract A (tool-call), adapter zero-shot thắng prompt mạnh nhất của base (few-shot): pass^k 0.27 → 1.00, token / task giải được giảm khoảng 3.9 lần (13283 → 3396) vì không phải mang ví dụ trong prompt (1056 so với 1920 token prompt mỗi call) và không phí lượt hỏng. Trên contract B (SQL, không train) không thấy regression: pass^k 0.17 → 0.25 (delta +0.0833), tỉ lệ SQL đúng format 0.68 → 0.93. Mức tăng này nhỏ, trên 60 task, nên chỉ có thể nói adapter không làm hỏng SQL, không nên nói nó cải thiện SQL.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 1.00 (1.0, 30 task đầu) |
| n21-f16.gguf | 1198.2 | 0.97 (0.9667) |
| n21-Q8_0.gguf | 639.4 | 0.97 (0.9667) |
| n21-Q4_K_M.gguf | 396.7 | 0.93 (0.9333) |

Export làm mất một ít điểm: trên 30 task đầu, f16 và Q8_0 rớt 1 task (pass^k 0.9667, pass^1 0.9889), Q4_K_M rớt 2 task (0.9333). f16 cũng rớt như Q8_0, nên phần mất không chỉ do quantize mà còn do đổi runtime (llama-server, chat template trong GGUF thay cho tokenizer HF) và sampling ở temperature 0.7. Chat template có nằm trong GGUF (4168 ký tự), `enable_thinking=false` được gửi qua template kwargs.

## 5 · Điều chúng tôi chưa chắc
- Một seed, một lần train, k = 3; 60 task mỗi contract, export chỉ đo 30 task: chênh lệch 1–2 task (≈ 0.03–0.07 pass^k) nằm trong mức nhiễu.
- Adapted đạt 1.00 trên dev; dev và train cùng sinh từ một thế giới LogiX và cùng 5 luật, nên điểm cao có thể chỉ phản ánh phân phối gần train (split theo `task_id`, script `assert` không trùng, nhưng không phải out-of-distribution).
- Run trên Kaggle đầu tiên OOM ở `base·tool·few` với batch sinh 16 (T4 15 GB). CP3 được chạy lại với batch 4 và chia 2 GPU (base ở GPU 0, adapted ở GPU 1) bằng `tools/cp3_2gpu.py` (notebook `notebooks/Lab21_kaggle_eval.ipynb`), gọi đúng `evaluate.run` với cùng tham số như `steps/3_compare.py` (cùng task IDs, k, temperature, seed theo step), rồi ghép `compare.json` / `summary.md` theo đúng logic của script. Batch chỉ ảnh hưởng padding, nhưng sampling trên GPU với batch khác có thể không tái lập từng token.
- Laptop RTX 2050 4 GB bị OOM khi train full nên mọi số liệu đều từ Kaggle T4. Không chạy many-shot và không làm thí nghiệm bonus.
