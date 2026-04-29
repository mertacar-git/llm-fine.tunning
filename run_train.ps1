param(
    [string]$InputJson = "data/finance_dataset_template.json",
    [string]$TrainJsonl = "data/train.jsonl",
    [string]$OutputDir = "outputs/lora-qwen2-1.5b",
    [string]$ModelName = "Qwen/Qwen2-1.5B-Instruct",
    [int]$Epochs = 2
)

$ErrorActionPreference = "Stop"

Write-Host "==> Activating virtual environment (.venv)"
if (-not (Test-Path ".venv\Scripts\Activate.ps1")) {
    throw "Virtual environment not found. Run: python -m venv .venv"
}

. .\.venv\Scripts\Activate.ps1

Write-Host "==> Installing dependencies"
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "==> Preparing dataset"
python prepare_data.py --input $InputJson --output $TrainJsonl

Write-Host "==> Starting LoRA training"
python train.py --dataset-path $TrainJsonl --output-dir $OutputDir --model-name $ModelName --epochs $Epochs

Write-Host "==> Training completed"
Write-Host "Model adapter path: $OutputDir"
