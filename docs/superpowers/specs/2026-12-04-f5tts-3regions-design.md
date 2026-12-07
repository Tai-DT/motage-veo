# Thiết kế Bộ TTS Giáo Viên Ngoại Ngữ Mới (F5-TTS + Data Người Thật 3 Miền)

**Mục tiêu:** Thay thế hoàn toàn engine `VieNeu-TTS-v3-Turbo` bằng hệ thống TTS mới train từ dữ liệu thu âm người thật miễn phí, sạch bản quyền thương mại (`CC-BY-4.0` / `Apache 2.0` / `CC0` / `MIT`), đạt tiêu chuẩn phát âm chuẩn, rõ ràng, dễ nghe cho giáo viên ngoại ngữ Việt–Nhật đủ 3 miền (Bắc – Trung/Huế – Nam) với 2 tông giọng chủ đạo: **Thầy giáo trẻ ấm trầm** và **Cô giáo trẻ ấm dễ thương**.

---

## 1. Kiến trúc 3 tầng mới

- **Layer 1 — Script Rewriter & Kanji Guard (Giữ nguyên hệ thống đã đạt gate):**
  - `Qwen/Qwen3-4B` QLoRA (`Apache 2.0`) + `FugashiAnalyzer` + `spoken.py` budgeter (`<= 6.75s` cho shot 8s).
- **Layer 2a — Vietnamese TTS Engine mới (`F5-TTS`):**
  - **Codebase & Base Checkpoint:** `SWivid/F5-TTS` (`MIT`) khởi tạo từ `coutMinh/f5tts-vietnamese-finetuned` (`MIT`).
  - **Lý do chọn F5-TTS:** Kiến trúc Flow Matching DiT + Vocos 24kHz tạo âm sắc tự nhiên, truyền cảm, độ trong và âm trầm/dễ thương vượt trội so với nano-codec của VieNeu, đồng thời hỗ trợ fine-tune đa speaker theo vùng miền.
  - **Multi-Speaker Registry (6 hồ sơ 3 miền):**
    - `bac_nam_warm` (Thầy trẻ miền Bắc ấm trầm)
    - `bac_nu_cute` (Cô trẻ miền Bắc ấm dễ thương)
    - `hue_nam` / `hue_nu` (Thầy/Cô miền Trung giọng Huế)
    - `nam_nam_warm` / `nam_nu_cute` (Thầy/Cô miền Nam)
- **Layer 2b — Japanese TTS Engine:**
  - `Qwen/Qwen3-TTS-12Hz-1.7B-Base` / `VoiceDesign` (`Apache 2.0`, đã đạt `ja_ker: 0.0057`), tinh chỉnh SFT đồng bộ cặp tông giọng Nam ấm trầm / Nữ dễ thương tương ứng.
- **Layer 3 — ASR Pronunciation Gate & Acoustic Stitcher:**
  - `kotoba-tech/kotoba-whisper-v2.0` (`Apache 2.0`) cho JA + `openai/whisper-large-v3-turbo` (`MIT`) cho VI, stitcher `-16 LUFS` / `24kHz mono`.

---

## 2. Nguồn Data Thu Thập Trên Mạng (100% Thương Mại An Toàn)

| Nguồn | License đã kiểm chứng | Vai trò |
| :--- | :--- | :--- |
| `doof-ferb/fpt_fosd` | `CC-BY-4.0` | 25,917 câu thu âm người thật `48kHz` của FPT Open Speech; lọc & phân cụm speaker 3 miền |
| `ngoctrinh1209/vietnamese-tts` | `Apache 2.0` | 19,962 câu đọc truyện/tự nhiên (`22.05kHz`, ~20.5 GB) |
| `tranhieudao/vietnamese-tts` | `CC-BY-4.0` | 2,601 câu giọng nam rõ (`24kHz`) |
| `google/fleurs` (`vi_vn`, `ja_jp`) | `CC-BY-4.0` | Dữ liệu chuẩn đọc sạch đa ngôn ngữ |
| `mozilla-foundation/common_voice_17_0` | `CC0 1.0` | Dữ liệu mở đa vùng miền |
| YouTube `Creative Commons (CC-BY)` (tùy chọn cho giọng Huế) | `CC-BY` | Thu thập riêng podcast/đọc truyện giọng Huế có nhãn CC-BY, tách giọng sạch bằng VAD + ASR filter |

*(Tiếp tục chặn cứng các bộ NC: `VieNeu-TTS-1000h`, `VieNeu-TTS-140h`, `viet_bud500`, `ViMD_Dataset`, `ViInstruct`, `PhoAudiobook`, `viVoice`, `VIVOS`, `JSUT`, `JVS`.)*

---

## 3. Pipeline Thu Thập, Lọc Sạch & Huấn Luyện (Chạy trên `motage-l4` 24GB VRAM)

1. **Stage A — Thu thập & Lọc chất lượng phòng thu (`curate_f5_corpus.py`):**
   - Chuẩn hoá về `24kHz mono`, cắt silence, loại bỏ clip nhiễu/clipping (`SNR < 20dB`, `< 2.0s` hoặc `> 12.0s`).
   - Chạy `openai/whisper-large-v3-turbo` chấm lại từng clip: chỉ giữ mẫu có **`CER <= 0.03`** (bảo đảm phát âm chuẩn 100%, không nuốt chữ/sai dấu).
   - Phân cụm speaker bằng `speechbrain/spkrec-ecapa-voxceleb` + phân loại vùng miền bằng `thangquang09/wav2vec2-base-vi-accent-classification` (`MIT`) + đo cao độ F0 (tìm cụm Nam trầm `95–135 Hz` và Nữ sáng ấm `205–255 Hz`).
   - Xuất Top 2–3 speaker xuất sắc nhất mỗi miền kèm clip nghe thử để duyệt bằng tai trước khi train.
2. **Stage B — Fine-tune `F5-TTS` (`train_f5_tts.py`):**
   - Khởi tạo từ `coutMinh/f5tts-vietnamese-finetuned` (`MIT`), fine-tune trên tập speaker 3 miền đã lọc sạch (mỗi speaker `15–60 phút` sạch hoặc full corpus multi-speaker).
3. **Stage C — Kiểm định & Tích hợp `motage`:**
   - Chạy lại `run_eval.py` (đảm bảo `vi_cer <= 0.03`, `lufs_delta <= 1.0`, `duration_fit_rate == 1.0`) và cập nhật `ShotSynthesizerService` + `project.yaml` hỗ trợ chọn giọng theo vùng miền (`voice_profile`).
