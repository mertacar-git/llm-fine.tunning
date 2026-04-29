import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def infer_with_lora(base_model: str, adapter_path: str, prompt: str, max_new_tokens: int = 256) -> str:
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
        )
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def infer_with_airllm(model_dir: str, prompt: str, max_new_tokens: int = 256) -> str:
    from airllm import AutoModel

    model = AutoModel.from_pretrained(model_dir)
    output = model.generate(prompt, max_new_tokens=max_new_tokens)
    return str(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with LoRA adapter or AirLLM.")
    parser.add_argument("--prompt", required=True, help="Prompt text.")
    parser.add_argument("--base-model", default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="outputs/lora-qwen2-1.5b")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--engine", choices=["lora", "airllm"], default="lora")
    args = parser.parse_args()

    if args.engine == "airllm":
        model_dir = args.adapter_path if Path(args.adapter_path).exists() else args.base_model
        result = infer_with_airllm(model_dir=model_dir, prompt=args.prompt, max_new_tokens=args.max_new_tokens)
    else:
        result = infer_with_lora(
            base_model=args.base_model,
            adapter_path=args.adapter_path,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
        )
    print(result)


if __name__ == "__main__":
    main()
