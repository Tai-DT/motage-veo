# Design Spec: Hệ Thống LMM & Giọng Nói Song Ngữ Việt–Nhật Trên Google Colab Cho Video Học Tiếng Nhật (`motage-veo`)

**Ngày:** 2026-12-04  
**Phạm vi:** Phân hệ chuẩn hoá lời giảng, tổng hợp giọng nói song ngữ Việt–Nhật (1 giọng giáo viên thống nhất trên 2 engine chuyên biệt), và hậu kiểm phát âm ASR chạy trên Google Colab GPU, tích hợp vào `motage`.

---

## 1. Bối Cảnh & Vấn Đề Cần Giải Quyết

Trong bản dựng thử nghiệm [projects/n5-l01-test/project.yaml](../../../projects/n5-l01-test/project.yaml) và [src/motage/render/tts.py](../../../src/motage/render/tts.py), luồng âm thanh hiện tại gặp 4 điểm nghẽn khiến video bài giảng N5 **khó nghe**:

1. **Đọc thô kiểu từ điển:** `edge-tts` (`vi-VN-HoaiMyNeural`, `ja-JP-NanamiNeural`) đọc nguyên văn dòng flashcard (`"Học sinh, sinh viên. Tôi là sinh viên."`), thiếu ngữ điệu sư phạm, thiếu ngắt nghỉ sau từ khoá, và dễ đọc gượng các ký hiệu như `N5`, dấu gạch chéo `/`, hay ghi chú trong ngoặc.
2. **Rủi ro đọc sai Kanji đồng âm:** Hàm `speakable()` hiện chỉ xoá markup `[furigana]` bằng regex mà không kiểm tra hình thái học; những từ đồng âm hoặc phụ thuộc ngữ cảnh (như `大家`, `日本`, `一日`, `私`) có thể bị TTS tự đoán sai cách đọc.
3. **Tràn thời lượng cảnh Veo:** Trong [src/motage/render/compose.py](../../../src/motage/render/compose.py), nếu tổng thời lượng thoại vượt quá `base - (LEAD + TAIL)` (`LEAD = 0.4s`, `TAIL = 0.5s`, `GAP = 0.35s`), `build_segment()` sẽ đóng băng khung hình cuối (`tpad=stop_mode=clone`), làm mất nhịp chuyển động tự nhiên của cảnh quay.
4. **Ràng buộc bản quyền thương mại:** Như đã ghi nhận ở Noryokudo ([models/README.md](/Volumes/SecondaryDisk/Kai-dev/noryokudo/models/README.md)), mọi mô hình và tập dữ liệu huấn luyện phải sử dụng giấy phép cho phép thương mại (`Apache 2.0`, `MIT`, `BSD-3-Clause`, `CC0 1.0`, `CC-BY`).

---

## 2. Mục Tiêu Thiết Kế & Ràng Buộc Đã Chốt

| Hạng mục | Quyết định đã thống nhất |
| :--- | :--- |
| **Chất giọng mục tiêu** | **1 giọng giáo viên thống nhất** nói cả tiếng Việt lẫn tiếng Nhật (mặc định giáo viên nữ ấm, rõ âm, nhịp độ phù hợp người mới học N5). |
| **Kiến trúc giọng (Hướng C)** | Tách **2 engine chuyên biệt** (`VieNeu-TTS` cho tiếng Việt, `Qwen3-TTS-1.7B` cho tiếng Nhật) neo chung **1 mỏ neo giọng mẫu `teacher_ref.wav`** + bộ ghép âm học để tối đa độ chuẩn từng ngôn ngữ. |
| **Phạm vi "LMM dễ nghe hơn"** | Đủ 3 lớp: **(1)** LMM biên tập lời giảng & kiểm đọc Kanji → **(2)** Song engine TTS chung timbre → **(3)** Cổng ASR tự kiểm tra & đọc lại nếu phát âm sai. |
| **Hạ tầng Train & Inference** | Cả huấn luyện lẫn suy luận đều chạy trên **Google Colab GPU** (ưu tiên `L4 24GB VRAM` cho huấn luyện `bf16` và inference thường trú; quản lý chặt quỹ hiện có `290.98 compute units`). |
| **Bản quyền thương mại** | Chỉ dùng mô hình và dữ liệu **Apache 2.0 / MIT / BSD-3-Clause / CC0 / CC-BY**. Loại bỏ hoàn toàn tài nguyên `NC` / research-only. |

---

## 3. Kiến Trúc Tổng Thể & Phân Bổ Tài Nguyên

```mermaid
flowchart LR
    A["motage render / project.yaml"] --> B["tts.py (Cache + Colab Client)"]
    B -->|"ShotContext + text + budget"| C["Colab FastAPI Server (L4 24GB)"]
    C --> D["Lớp 1: Qwen3-4B QLoRA + fugashi\n(Biên tập lời giảng + Guard Kanji + Budget)"]
    D -->|"Segments [ja]"| E["Branch Nhật: Qwen3-TTS-1.7B\n(SFT/LoRA chung teacher_ref.wav)"]
    D -->|"Segments [vi]"| F["Branch Việt: VieNeu-TTS\n(LoRA + embedding chung teacher_ref.wav)"]
    E --> G["Acoustic Stitcher\n(-16 LUFS, EQ match, crossfade, pause)"]
    F --> G
    G --> H["Lớp 3: ASR Gate\n(kotoba-whisper-v2.0 + Whisper-VI)"]
    H -->|"Đạt chuẩn"| B
    H -->|"Sai đọc / méo dấu (tối đa 2 lần)"| D
```

### 3.1 Ngân sách VRAM trên Colab L4 (`24 GB`)
- **Huấn luyện (chạy từng phiên độc lập trên L4, `bf16`):**
  - Lớp 1 (`Qwen/Qwen3-4B` QLoRA 4-bit): vừa trong L4 24GB.
  - Nhánh Việt (`pnnbao-ump/VieNeu-TTS` LoRA + speaker embedding 192 chiều): ~`6 GB` VRAM.
  - Nhánh Nhật (`Qwen/Qwen3-TTS-12Hz-1.7B-Base` SFT/LoRA): `L4 24GB` đảm bảo `bf16` không bị tràn bộ nhớ (không train 1.7B trên T4 16GB).
- **Inference Server thường trú trên L4 (`~15–17 GB / 24 GB`):**
  - `Qwen/Qwen3-4B` (4-bit): ~`3–3.5 GB`
  - `pnnbao-ump/VieNeu-TTS` (LoRA + 192-dim embedding): ~`1.5–2 GB`
  - `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`bf16` + FlashAttention 2): ~`5.5–6.5 GB`
  - `kotoba-tech/kotoba-whisper-v2.0` (`Apache 2.0`) + `openai/whisper-large-v3-turbo` (`MIT`): ~`4–5 GB`

---

## 4. Thiết Kế Chi Tiết Từng Thành Phần

### 4.1 Lớp 1 — LMM Biên Tập Lời Giảng & Kiểm Đọc (`Qwen3-4B` + `fugashi`/UniDic)

#### Hợp đồng dữ liệu (`SpokenScript`)
Đầu vào nhận ngữ cảnh cảnh quay từ `Shot` + `Overlay` trong [src/motage/schema.py](../../../src/motage/schema.py):
```json
{
  "shot_id": "s01",
  "level": "N5",
  "target_duration_sec": 8.0,
  "vo_budget_sec": 6.75,
  "word": "学生",
  "reading": "がくせい",
  "meaning": "học sinh, sinh viên",
  "voiceover": {
    "ja": "学生。私[わたし]は学生[がくせい]です。",
    "vi": "Học sinh, sinh viên. Tôi là sinh viên."
  },
  "mode": "per_lang_tracks"
}
```
> *Lưu ý tính toán ngân sách thời lượng khớp [compose.py](../../../src/motage/render/compose.py):* Hàm `shot_segment()` tính `seg_d = max(base, LEAD + vo_total + TAIL)` với `LEAD = 0.4s`, `TAIL = 0.5s`, `GAP = 0.35s` và `vo_total = dur(ja) + GAP + dur(vi)`. Để video không phải đóng băng khung hình cuối (`tpad`), tổng thoại 2 track `dur(ja) + dur(vi)` phải thỏa `<= target_duration_sec - LEAD - TAIL - GAP` (`6.75s` với shot `8.0s`). Kiểu `per_lang_tracks` là mặc định để khớp trực tiếp với timeline phụ đề `ja` rồi `vi` sẵn có; có thể mở rộng thêm `interleaved` về sau nếu xuất kèm mảng timestamp cho từng phụ đề.

Đầu ra là chuỗi `segments` đã chuẩn hoá:
```json
{
  "shot_id": "s01",
  "ja_segments": [
    {"text": "学生", "synth_text": "がくせい", "rate": 0.88, "pause_after_ms": 380},
    {"text": "私[わたし]は学生[がくせい]です。", "synth_text": "私は学生です。", "reading_kana": "わたしはがくせいです。", "rate": 0.94, "pause_after_ms": 150}
  ],
  "vi_segments": [
    {"text": "Nghĩa là học sinh, hay sinh viên. Ví dụ: tôi là sinh viên.", "rate": 0.96, "pause_after_ms": 150}
  ],
  "estimated_total_sec": 6.1
}
```

#### Quy tắc biên tập & Lá chắn đọc đúng
1. **Chuẩn hoá lời giảng tiếng Việt:**
   - Biến cụm liệt kê thô (`"Vâng, dạ, có"`, `"học sinh, sinh viên"`) thành câu giảng ngắn gọn, tự nhiên cho người nghe.
   - Chuẩn hoá ký tự dễ đọc vấp theo quy ước đã dùng ở [140_regen_vocab_audio_readings.py](/Volumes/SecondaryDisk/Kai-dev/noryokudo/pipeline/140_regen_vocab_audio_readings.py) (xử lý ngoặc, dấu `/`, `・`), đồng thời phiên âm chữ cái/số (`N5` → `"Nờ năm"`, `JLPT` → `"giây eo pi ti"`).
   - Tuân thủ nghiêm ngân sách âm tiết/mora để tổng thời lượng không vượt `vo_budget_sec`.
2. **Kanji Reading Guard tất định (`fugashi`/UniDic):**
   - Áp dụng cơ chế từ [127_build_vocab_audio.py](/Volumes/SecondaryDisk/Kai-dev/noryokudo/pipeline/127_build_vocab_audio.py): chạy `fugashi` trên từ vựng mục tiêu và từng cụm `[base][rt]` của câu ví dụ.
   - Bất kỳ từ Kanji nào có đọc thử lệch khỏi `reading` hoặc `[rt]` chuẩn trong DB sẽ tự động chuyển `synth_text` của từ đó sang kana thuần trước khi vào `Qwen3-TTS`. Phụ đề video (`subtitle`) vẫn giữ Kanji + `[furigana]` cho người học đọc.
3. **Huấn luyện QLoRA cho `Qwen/Qwen3-4B` (`Apache 2.0`):**
   - Trích xuất ~`2,000–3,000` thẻ từ vựng/ví dụ từ `jlpt.sqlite` của Noryokudo (ưu tiên N5/N4) -> chưng cất tập `(RawCard -> SpokenScript JSON)` và lọc tự động mọi mẫu làm méo nghĩa, lệch ví dụ Nhật, hoặc vượt ngân sách thời lượng.
   - Train QLoRA 4-bit trên Colab L4 (`PEFT`, `bf16`, rank `16–32`), chỉ lưu adapter gọn nhẹ.

---

### 4.2 Lớp 2 — Dữ Liệu Sạch, Train Song Engine Chung `teacher_ref.wav` & Ghép Âm Học

#### Kiểm toán bản quyền dữ liệu & mô hình (`License Allowlist`)
| Thành phần | Model / Dataset | Giấy phép | Trạng thái |
| :--- | :--- | :--- | :--- |
| LMM biên tập | `Qwen/Qwen3-4B` | `Apache 2.0` | Được phép thương mại |
| Engine TTS Việt | `pnnbao-ump/VieNeu-TTS` | `Apache 2.0` | Được phép thương mại |
| Dataset TTS Việt | `pnnbao-ump/VieNeu-TTS-140h`, `VietBud500`, `Common Voice VI` | `Apache 2.0`, `Apache 2.0`, `CC0 1.0` | Được phép thương mại |
| Engine TTS Nhật | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` + `Tokenizer-12Hz` | `Apache 2.0` | Được phép thương mại |
| Dataset TTS Nhật | `Mozilla Common Voice (ja)` + dữ liệu tổng hợp từ `Qwen3-TTS-Base` / tham chiếu `hexgrad/Kokoro-82M` | `CC0 1.0`, `Apache 2.0` | Được phép thương mại |
| Cổng ASR Nhật | `kotoba-tech/kotoba-whisper-v2.0` | `Apache 2.0` | Được phép thương mại |
| Cổng ASR Việt | `openai/whisper-large-v3-turbo` / `vinai/PhoWhisper` | `MIT` / `BSD-3-Clause` | Được phép thương mại |
| **Danh sách cấm** | `VieNeu-TTS-1000h`, `VIVOS`, `PhoAudiobook`, `capleaf/viVoice`, `JVS audio`, `JSUT`, `F5-TTS-VI`, `Qwen2.5-3B` | `CC-BY-NC` / Gated / Research | **LOẠI BỎ HOÀN TOÀN** |

#### Tuyển chọn 1 mỏ neo giọng giáo viên (`teacher_ref.wav`)
- Chọn **1 speaker phòng thu duy nhất** từ `pnnbao-ump/VieNeu-TTS-140h` (`Apache 2.0`) với tiêu chí: giọng nữ ấm, phát âm tròn chữ, độ sạch tín hiệu cao (SNR cao, không tiếng vang), có tối thiểu `10–30 phút` (`100–300` câu ngắn `3–15s`).
- Cắt trích `1` đoạn mẫu **`teacher_ref.wav` (`8–12 giây`, `24kHz mono`)** + `teacher_ref_vi.txt` làm mỏ neo duy nhất cho cả hai nhánh.

#### Huấn luyện 2 nhánh trên Colab L4
1. **Nhánh Việt (`pnnbao-ump/VieNeu-TTS`):**
   - Xuất dữ liệu đúng định dạng `finetune/dataset/metadata.csv` (`file_name|text`) + `raw_audio/*.wav` (`3–15s`) từ tập `100–300` câu của speaker đã chọn.
   - Train LoRA (`PEFT`, ~`6 GB VRAM`) để xuất **LoRA adapter + 192-dim speaker embedding**. Inference chạy nhanh, ổn định dấu thanh tiếng Việt và từ mượn (`N5`).
2. **Nhánh Nhật (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`):**
   - **Tạo & lọc tập dữ liệu Nhật mang timbre giáo viên:** Kết hợp câu JLPT N5–N1 (Noryokudo) và câu đọc chuẩn từ `Mozilla Common Voice JA` (`CC0`), tổng hợp bằng `Qwen/Qwen3-TTS-12Hz-1.7B-Base` với `language="Japanese"` + `x_vector_only_mode=True` dùng `teacher_ref.wav` (tránh truyền `ref_text` tiếng Việt gây dính ngữ điệu Việt). Lọc gắt các mẫu đạt **2 điều kiện**: `kotoba-whisper-v2.0` + `fugashi` cho sai số kana `= 0%` và điểm tương đồng âm sắc (speaker embedding cosine similarity với `teacher_ref.wav`) nằm ở nhóm cao nhất.
   - **Fine-tune ổn định:** Chạy `prepare_data.py` (`Qwen/Qwen3-TTS-Tokenizer-12Hz`) với **cùng `ref_audio = teacher_ref.wav` cho mọi mẫu** trong `train_raw.jsonl`, sau đó train `sft_12hz.py` (`bf16`, **`--lr 2e-6`** theo kinh nghiệm tránh tăng tốc/lặp chữ của Qwen3-TTS, `--speaker_name noryokudo_teacher`).

#### Bộ ghép âm học liền mạch (`Acoustic Stitcher`)
- Chuẩn hoá toàn bộ đầu ra của cả `VieNeu-TTS` và `Qwen3-TTS` về `24kHz mono`, neo độ lớn quanh **`-16 LUFS`** (true peak `-1.5 dBTP`), lọc high-pass `80 Hz` và khớp cân bằng âm sắc (EQ tilt/room matching) để chuyển giọng giữa `[ja]` và `[vi]` nghe như cùng một micro.
- Fade-in/fade-out `15–25ms` ở mép mỗi cụm để triệt tiếng tách, chèn khoảng lặng `pause_after_ms` theo kịch bản Lớp 1.

---

### 4.3 Lớp 3 — Cổng Hậu Kiểm Phát Âm (`ASR Self-Check Gate`)

Trước khi trả audio về `motage`, mọi cụm sau tổng hợp đều đi qua cổng hậu kiểm ngay trên Colab GPU:
1. **Kiểm tra cụm `[ja]` (`kotoba-tech/kotoba-whisper-v2.0`):** Nhận dạng lại audio -> đưa qua `fugashi` lấy chuỗi kana -> đối chiếu với `reading_kana` chuẩn. Nếu lệch mora/đọc sai Kanji -> tự động thay hoàn toàn bằng `reading_kana` thuần + giảm tốc độ `rate * 0.94` rồi tổng hợp lại (tối đa `2` lần).
2. **Kiểm tra cụm `[vi]` (`openai/whisper-large-v3-turbo` / `PhoWhisper`):** Nhận dạng lại audio -> tính CER có xét dấu thanh và kiểm tra bảo toàn từ khoá chính. Nếu vượt ngưỡng lỗi -> viết lại câu đơn giản hơn hoặc tổng hợp lại (tối đa `2` lần).
3. **Kiểm tra vật lý tín hiệu:** Chặn clip rỗng, clipping (> `-0.5 dBTP`), hụt âm cuối câu, hoặc vượt `vo_budget_sec`. Nếu sau `2` lần sửa vẫn cảnh báo, ghi log metadata vào response để phục vụ rà soát.

---

### 4.4 Tích Hợp Với `motage-veo` & Bảo Toàn Hợp Đồng `compose.py`

- **Giữ tương thích ngược với [src/motage/render/compose.py](../../../src/motage/render/compose.py):**
  - `SynthFn = Callable[[str, str, Path], tuple[Path, float]]` vẫn hoạt động bình thường với các unit test hiện tại.
  - Mở rộng `tts.py` nhận ngữ cảnh `Shot` (`shot_context`: `word`, `reading`, `meaning`, `duration`, `voiceover_pair`) khi gọi từ `shot_segment` để Lớp 1 biên tập đồng bộ cả `ja` và `vi` trong cùng ngân sách `base - LEAD - TAIL - GAP`, đồng thời trả 2 file track `ja` và `vi` (hoặc track ghép khi cấu hình) khớp tuyệt đối với timeline phụ đề của `subtitles.chunk()` trong `compose.py`.
- **Cache & Fallback:**
  - `MOTAGE_TTS_BACKEND=colab|edge` (mặc định dùng `colab` khi `MOTAGE_COLAB_TTS_URL` được cấu hình, có fallback an toàn sang `edge` nếu bật tuỳ chọn `MOTAGE_TTS_FALLBACK=edge`, hoặc fail-fast trong chế độ sản xuất `strict`).
  - Hash cache bao gồm `(backend, model_version, lang, voice_id, rate, canonical_input)` đặt trong `tmp/tts` / thư mục cache dùng chung để không tốn GPU Colab khi render lại cùng câu.

---

## 5. Tổ Chức Mã Nguồn Dự Kiến

```text
motage-veo/
├── src/motage/
│   ├── render/
│   │   ├── tts.py                  # Client Colab + disk cache + edge fallback + license/health check
│   │   ├── spoken.py               # (Mới) Schema SpokenScript & ShotContext serializer cho Lớp 1
│   │   └── compose.py              # Truyền ShotContext an toàn vào tts, giữ nguyên SynthFn mặc định
├── colab_lmm/                      # (Mới) Gói script train & inference chạy trên Google Colab L4
│   ├── scripts/
│   │   ├── 01_curate_vi_speaker.py # Chọn speaker sạch từ VieNeu-TTS-140h + trích teacher_ref.wav
│   │   ├── 02_build_script_data.py # Sinh tập train Lớp 1 từ Noryokudo jlpt.sqlite
│   │   ├── 03_train_script_lmm.py  # QLoRA Qwen3-4B
│   │   ├── 04_train_vieneu_lora.py # LoRA + speaker embedding trên VieNeu-TTS
│   │   ├── 05_curate_ja_corpus.py  # Tạo & lọc tập Nhật chung timbre (Common Voice JA + kotoba ASR)
│   │   └── 06_train_qwen3_tts.py   # prepare_data.py + sft_12hz.py (--lr 2e-6)
│   ├── server/
│   │   ├── app.py                  # FastAPI server (/v1/synth_shot, /health) trên Colab L4
│   │   ├── guard_ja.py             # fugashi Kanji Reading Guard
│   │   ├── stitcher.py             # LUFS, EQ match, crossfade, pause insertion
│   │   └── asr_gate.py             # kotoba-whisper-v2.0 + Whisper-VI verification
│   ├── eval/
│   │   ├── run_eval.py             # Chạy bộ test tự động (KER, VI CER, LUFS, Cosine Sim, Duration)
│   │   └── license_audit.py        # Tạo & kiểm tra LICENSE_AUDIT.md
│   └── notebooks/                  # Wrapper tối giản để chạy tuần tự qua colab CLI trên L4
└── tests/
    ├── test_spoken.py              # Unit test schema, duration budget, normalizer & cache key (không cần GPU)
    └── test_tts_colab_client.py    # Mock Colab server HTTP test + fallback behavior
```

---

## 6. Tiêu Chuẩn Nghiệm Thu & Quản Lý Quỹ Colab (`290.98 units`)

1. **Cổng đánh giá tự động (`eval/run_eval.py`) trước khi phát hành:**
   - **Kanji Homograph Suite:** bắt đúng `100%` bộ test các chữ dễ đọc sai (`大家`, `日本`, `一日`, `私`, `何`).
   - **Tiếng Nhật (50 câu N5/N4 kiểm thử):** `kotoba-whisper-v2.0` KER sau ASR Gate `<= 1%`, và **`0%` trên 5 từ khoá N5 Bài 1** (`学生`, `医者`, `あなた`, `いいえ`, `はい`).
   - **Tiếng Việt:** CER có dấu thanh qua `whisper-large-v3-turbo` / `PhoWhisper` `<= 3%` (gồm số & `N5` -> `"Nờ năm"`).
   - **Khớp khung cảnh quay:** `100%` shot thử nghiệm thỏa `LEAD + vo_total + TAIL <= s.duration` (`dur(ja) + dur(vi) <= 6.75s` với shot `8.0s`, không kích hoạt đóng băng khung hình cuối trên `n5-l01-test`).
   - **Đồng nhất 1 giọng giáo viên:** chênh lệch độ lớn Việt ↔ Nhật `<= 1.0 LUFS` quanh `-16 LUFS`; điểm tương đồng speaker embedding (so với `teacher_ref.wav`) trên cả nhánh `VieNeu-TTS` và `Qwen3-TTS` đều phải cao hơn rõ rệt so với nhóm speaker đối chứng cùng giới khác người trong `VieNeu-TTS-140h` / `Common Voice JA`.
   - **Sạch bản quyền:** xuất `LICENSE_AUDIT.md` xác nhận không có bất kỳ dependency `NC` nào.
2. **Kiểm chứng A/B không tốn thêm credit Google Flow:**
   - Giữ nguyên 5 clip Veo đã chấm điểm trong [projects/n5-l01-test/project.yaml](../../../projects/n5-l01-test/project.yaml), chỉ chạy lại khâu tổng hợp tiếng & render (`0` credit Veo mới) để xuất bản v2 so sánh nghe trực tiếp với bản `edge-tts` đầu tiên.
3. **Kỷ luật quỹ Colab (`290.98 compute units`):**
   - Mỗi khâu train lưu checkpoint ngay; dừng đánh giá chất lượng dữ liệu trước khi tăng epoch nếu loss/eval không cải thiện.
   - Server inference chỉ bật trong phiên render bài học theo lô, tự động giải phóng hoặc đóng phiên sau khi hoàn thành để không đốt compute unit khi chờ.
