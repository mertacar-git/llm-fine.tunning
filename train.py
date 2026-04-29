import argparse
from dataclasses import asdict

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from config import TrainConfig


def load_model_and_tokenizer(cfg: TrainConfig):
    quant_config = None
    if cfg.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    return model, tokenizer


def run_train(cfg: TrainConfig) -> None:
    print("Training config:", asdict(cfg))
    dataset = load_dataset("json", data_files=cfg.dataset_path, split="train")
    model, tokenizer = load_model_and_tokenizer(cfg)

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        warmup_ratio=cfg.warmup_ratio,
        fp16=True,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        args=training_args,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"LoRA model saved: {cfg.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoRA adapter for a lightweight LLM.")
    parser.add_argument("--dataset-path", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="outputs/lora-qwen2-1.5b")
    parser.add_argument("--model-name", default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    cfg = TrainConfig(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )
    run_train(cfg)


if __name__ == "__main__":
    main()
