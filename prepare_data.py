import argparse
import json
from pathlib import Path


def normalize_record(record: dict) -> dict:
    if "instruction" in record and "output" in record:
        return {
            "instruction": str(record["instruction"]).strip(),
            "input": str(record.get("input", "")).strip(),
            "output": str(record["output"]).strip(),
        }
    if "prompt" in record and "response" in record:
        return {
            "instruction": str(record["prompt"]).strip(),
            "input": "",
            "output": str(record["response"]).strip(),
        }
    raise ValueError("Record must include either instruction/output or prompt/response keys.")


def build_text_sample(record: dict) -> str:
    instruction = record["instruction"]
    input_text = record.get("input", "")
    output = record["output"]

    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output}"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def convert_json_to_jsonl(input_path: Path, output_path: Path) -> None:
    with input_path.open("r", encoding="utf-8") as infile:
        raw = json.load(infile)
    if not isinstance(raw, list):
        raise ValueError("Input JSON must be a list of objects.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as outfile:
        for item in raw:
            normalized = normalize_record(item)
            outfile.write(json.dumps({"text": build_text_sample(normalized)}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare training dataset for SFT.")
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output", default="data/train.jsonl", help="Path to output JSONL file.")
    args = parser.parse_args()

    convert_json_to_jsonl(Path(args.input), Path(args.output))
    print(f"Dataset prepared: {args.output}")


if __name__ == "__main__":
    main()
