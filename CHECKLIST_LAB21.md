# LAB 21 · Checklist việc cần làm

Đường: **LogiX** (mặc định) · Model: `Qwen/Qwen3-0.6B` · Máy train/eval: **Kaggle GPU T4** · Bài cá nhân.
Hướng dẫn chi tiết: [HUONG_DAN_LAB21.md](HUONG_DAN_LAB21.md) · Notebook: [notebooks/Lab21_kaggle.ipynb](notebooks/Lab21_kaggle.ipynb).

> Laptop RTX 2050 4 GB: smoke train chạy được (32 dòng, 1.9 phút) nhưng train full bị **CUDA out of memory** ở step 4/130
> → chuyển CP1–CP4 sang Kaggle.

## 0 · Chuẩn bị
- [x] Cài `requirements.txt` local, `pytest` → 43 passed
- [x] Tạo notebook Kaggle `notebooks/Lab21_kaggle.ipynb`
- [x] Kaggle: tạo notebook mới → File → Import Notebook → chọn `Lab21_kaggle.ipynb`
- [x] Kaggle Settings: **Accelerator = GPU T4 x2** (hoặc P100), **Internet = On** (cần xác minh SĐT)
- [x] Điền `TEAM.md` (tên, MSSV, lớp L3B, vai trò, đóng góp)

## CP1 · Mask audit (ô "Bước 1")
- [x] Đã chạy local: decision = 37/1194 token (3.1%), everything = 1194/1194, tool result không mang loss
- [x] Viết 3–5 câu nhận xét cuối `submission/mask_audit.md`, xoá dòng `<!-- auto -->`

## CP2 · Train (ô "Bước 2")
- [x] `--smoke` chạy hết không lỗi
- [x] Train full (r=16, α=32, all-linear, lr 2e-4, 1 epoch, 1040 dòng) → `adapters/n21-lora/`
- [x] Ghi config, rows, thời gian từ `train_meta.json` vào REPORT §2

## CP3 · So sánh (ô "Bước 3")
- [x] `3_compare.py` chạy xong → `results/base-*.json`, `adapted-*.json`, `compare.json`, `summary.md`
- [x] Điền REPORT §3 bằng đúng số trong `compare.json`

## CP4 · Export (ô "Bước 4")
- [x] `4_export.py --limit 30` → `results/export.json`, file GGUF trong `out/`

## Đưa kết quả về máy
- [x] Tải `lab21_results.zip` từ Output của Kaggle → giải nén đè `results/` và `submission/` vào repo local
      (lưu ý: `submission/mask_audit.md` trên Kaggle là bản mới sinh; giữ phần nhận xét của bạn)
- [ ] Upload `lab21_adapter.zip` + GGUF (Q4_K_M) lên HF/Drive, dán link vào REPORT

## Nộp
- [x] Hoàn thiện `submission/REPORT.md` (không còn `[điền …]`, ghi "Công cụ AI đã dùng: Claude Code")
- [x] `python verify.py` không còn `FAIL`
- [ ] Commit + push `results/`, `submission/`, `TEAM.md` (không commit adapter/GGUF/token)
- [ ] Repo public hoặc mời GV/TA
- [ ] Nộp link repo lên LMS trước 23h59
