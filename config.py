from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen2-1.5B-Instruct"
    dataset_path: str = "data/train.jsonl"
    output_dir: str = "outputs/lora-qwen2-1.5b"
    max_seq_length: int = 1024
    epochs: int = 2
    learning_rate: float = 2e-4
    train_batch_size: int = 1
    grad_accum_steps: int = 16
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 200
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_4bit: bool = True
