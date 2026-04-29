# LLM Fine-Tuning with LoRA + AirLLM (Low Resource Setup)

Bu proje, düşük donanımda (özellikle tek GPU ve sınırlı VRAM) bir LLM'i LoRA ile fine-tune edip verimli inference almak için hazırlanmış uçtan uca bir şablondur.

Temel hedef:
- 4-bit quantization ile eğitim maliyetini düşürmek
- Domain-specific bir asistan eğitmek (finans, coding, destek botu vb.)
- LoRA adapter çıktısını hızlıca test etmek
- İstenirse AirLLM ile daha verimli inference yapmak

## Proje Yapısı

```text
.
├─ config.py                 # Eğitim konfigürasyonu
├─ prepare_data.py           # JSON verisini SFT JSONL formatına çevirir
├─ train.py                  # LoRA fine-tuning scripti
├─ infer.py                  # LoRA veya AirLLM ile inference
├─ run_train.ps1             # Windows için tek komut eğitim akışı
├─ requirements.txt          # Python bağımlılıkları
├─ data/
│  └─ sample_dataset.json    # Örnek eğitim datası
│  └─ finance_dataset_template.json # Finans odaklı gerçekçi şablon
└─ llm_finetune.md           # Proje brief'i
```

## Kullanılan Teknolojiler

- Python 3.10+
- Hugging Face Transformers
- PEFT (LoRA)
- bitsandbytes (4-bit quantization)
- TRL (SFTTrainer)
- Datasets
- AirLLM

## Kurulum

### 1) Ortam oluştur

```bash
python -m venv .venv
```

Windows PowerShell:
```bash
.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source .venv/bin/activate
```

### 2) Bağımlılıkları yükle

```bash
pip install -r requirements.txt
```

Not:
- CUDA sürümüne göre `torch` kurulumu değişebilir.
- NVIDIA GPU kullanıyorsan resmi PyTorch kurulum komutu önerilir.

## Veri Formatı

Sistem iki formatı kabul eder:

1. Instruction format:
```json
{
  "instruction": "Soru veya görev",
  "input": "Opsiyonel ek bağlam",
  "output": "Beklenen cevap"
}
```

2. Prompt/response format:
```json
{
  "prompt": "Soru veya görev",
  "response": "Beklenen cevap"
}
```

`prepare_data.py`, bu formatları SFT için `text` alanı içeren JSONL yapısına dönüştürür.

## Eğitim Adımları

### 1) Örnek datayı hazırla

```bash
python prepare_data.py --input data/sample_dataset.json --output data/train.jsonl
```

Gerçekçi finans şablonu ile başlamak için:

```bash
python prepare_data.py --input data/finance_dataset_template.json --output data/train.jsonl
```

### 2) Eğitimi başlat

```bash
python train.py --dataset-path data/train.jsonl --output-dir outputs/lora-qwen2-1.5b --model-name Qwen/Qwen2-1.5B-Instruct --epochs 2
```

Script içinde:
- 4-bit quantization (`nf4`)
- LoRA target modülleri (q_proj, k_proj, v_proj, o_proj, gate/up/down proj)
- Gradient accumulation
- Cosine scheduler

çıktı olarak adapter ağırlıkları `outputs/lora-qwen2-1.5b` altına kaydedilir.

### Windows Tek Komut Akış (PowerShell)

Sırasıyla:
- `.venv` aktivasyonu
- bağımlılık kurulumu
- dataset hazırlama
- training

işlemlerini otomatik yapmak için:

```bash
powershell -ExecutionPolicy Bypass -File .\run_train.ps1
```

Özel parametre örneği:

```bash
powershell -ExecutionPolicy Bypass -File .\run_train.ps1 -InputJson data/finance_dataset_template.json -Epochs 3 -OutputDir outputs/lora-qwen2-1.5b-finance
```

## Inference

### A) LoRA adapter ile (önerilen başlangıç)

```bash
python infer.py --engine lora --base-model Qwen/Qwen2-1.5B-Instruct --adapter-path outputs/lora-qwen2-1.5b --prompt "Faiz artışı enflasyonu nasıl etkiler?"
```

### B) AirLLM ile

```bash
python infer.py --engine airllm --adapter-path outputs/lora-qwen2-1.5b --prompt "Python tuple neden immutable?"
```

Not:
- AirLLM kullanımında model dizini/uyumluluk sürüme göre değişebilir.
- İlk aşamada LoRA inference ile doğrulama yapmak daha güvenlidir.

## Konfigürasyon

`config.py` içindeki `TrainConfig` ile aşağıdaki parametreleri merkezi yönetebilirsin:
- model adı
- epoch
- learning rate
- batch size
- grad accumulation
- LoRA r/alpha/dropout
- 4-bit aç/kapat

## Donanım Notları

- 1.5B model + 4-bit quantization, sınırlı VRAM ortamlarında daha ulaşılabilir olur.
- Çok küçük VRAM varsa:
  - `max_seq_length` düşür
  - `train_batch_size=1` kullan
  - `grad_accum_steps` artır

## Yaygın Sorunlar

1. `bitsandbytes` kurulumu başarısız:
   - CUDA/Python sürüm uyumunu kontrol et.

2. OOM (Out Of Memory):
   - Sequence length düşür.
   - Gradient accumulation kullan.
   - 4-bit quantization açık olduğundan emin ol.

3. Tokenizer pad token hatası:
   - Kod otomatik olarak `eos_token` atar.

## Sonraki Geliştirme Önerileri

- Validation split + evaluation metric ekleme
- Experiment tracking (W&B / MLflow)
- Gradio/FastAPI demo endpoint
- Domain-specific büyük dataset entegrasyonu
- Adapter merge + model export pipeline

## Lisans

Kendi kullanım senaryona göre MIT veya özel lisans ekleyebilirsin.
