"""Train Layer 1 LoRA adapter on Qwen/Qwen3-4B (Apache 2.0) in native bf16 for SpokenScript rewriting."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def main(argv: list[str] | None = None) -> int:
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen/Qwen3-4B SpokenScript rewriter")
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--train-jsonl", type=Path, default=Path("/content/motage_repo/colab_lmm/data/script_train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")) / "qwen3_4b_script_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.model_id])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    rows = [json.loads(line) for line in args.train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:1600]  # N5/N4 first (~1600 pairs)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _tokenize(example: dict) -> dict:
        msgs = example["messages"]
        prompt_only = tok.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        p_ids = tok(prompt_only, truncation=True, max_length=384)["input_ids"]
        f_enc = tok(full_text, truncation=True, max_length=512)
        labels = [-100] * len(p_ids) + f_enc["input_ids"][len(p_ids) :]
        labels = labels[: len(f_enc["input_ids"])]
        f_enc["labels"] = labels
        return f_enc

    ds = Dataset.from_list(rows).map(_tokenize, remove_columns=list(rows[0].keys()))

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "runs"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8),
    )
    trainer.train()
    model.save_pretrained(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))
    print(f"OK: saved Qwen3-4B LoRA adapter -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
