# Commercial License Audit Report (`colab_lmm`)

**Status:** PASS (100% commercial-safe)

## Allowlisted Assets Used

| ID | Role | License | Commercial OK | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3-4B` | Layer 1 script rewriter & duration budget LMM | `Apache 2.0` | Yes | Alibaba Qwen3 dense model; Apache 2.0 commercial-safe |
| `pnnbao-ump/VieNeu-TTS` | Layer 2 Vietnamese specialist TTS repo | `Apache 2.0` | Yes | Phạm Nguyễn Ngọc Bảo VieNeu-TTS base model (Apache 2.0) |
| `pnnbao-ump/VieNeu-TTS-v3-Turbo` | Layer 2 Vietnamese specialist v3-Turbo model & presets (Ngọc Huyền) | `Apache 2.0` | Yes | Public ungated Apache 2.0 model weights and built-in studio presets |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Layer 2 Japanese specialist TTS backbone (SFT/LoRA) | `Apache 2.0` | Yes | Alibaba Qwen3-TTS base model; Apache 2.0 commercial-safe |
| `Qwen/Qwen3-TTS-Tokenizer-12Hz` | 12Hz discrete multi-codebook audio tokenizer | `Apache 2.0` | Yes | Official Qwen3-TTS tokenizer under Apache 2.0 |
| `hexgrad/Kokoro-82M` | Japanese reference synthesis benchmark | `Apache 2.0` | Yes | Kokoro-82M weights & permissive training stack under Apache 2.0 |
| `google/fleurs` | Optional multilingual attribution benchmark corpus | `CC-BY-4.0` | Yes | Google FLEURS public speech corpus under CC-BY-4.0 |
| `kotoba-tech/kotoba-whisper-v2.0` | Layer 3 Japanese ASR pronunciation gate | `Apache 2.0` | Yes | Kotoba Japanese Whisper v2.0 under Apache 2.0 |
| `openai/whisper-large-v3-turbo` | Layer 3 Vietnamese ASR diacritic/CER gate | `MIT` | Yes | OpenAI Whisper large-v3-turbo under MIT license |

## Explicitly Excluded Non-Commercial / Restricted Assets

- `pnnbao-ump/VieNeu-TTS-1000h` (`CC-BY-NC-4.0` gated)
- `thivux/phoaudiobook` (Gated research-only)
- `capleaf/viVoice` (`CC-BY-NC-SA-4.0` gated)
- `VIVOS` (`CC BY-NC-SA 4.0`) and `VLSP` benchmarks (restricted research)
- `JVS` audio (Saruwatari Lab restricts direct commercial use) & `JSUT` (`NC`)
- `F5-TTS-VI` (`CC-BY-NC-SA-4.0`)
- `Qwen/Qwen2.5-3B-Instruct` (`Qwen Research License`)
