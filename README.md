# English Emotion Classification (6-Class NLP Benchmark)

Comparative study of **TF-IDF + Logistic Regression** vs. **5 Fine-Tuned Transformers** (`DistilBERT`, `BERT-base`, `RoBERTa-base`, `ALBERT-base-v2`, `DeBERTa-v3-small`) on the `dair-ai/emotion` dataset, with **LIME explainability**, **LoRA fine-tuning**, and a **FastAPI + Gradio** deployment.

## Team & Stage Ownership
- **Person 1 (Ali Mohamed):** Stage 1 — Data acquisition, cleaning, locked splits (`GLOBAL_SEED=42`), TF-IDF baseline.
- **Person 2 (Abdelrahman):** Stage 2A — `DistilBERT` & `BERT-base` fine-tuning.
- **Person 3 (Omar Hany):** Stage 2B — `RoBERTa-base`, `ALBERT-base-v2`, & `DeBERTa-v3-small` fine-tuning.
- **Person 4 (Ali Ashraf):** Stage 3 — Master evaluation (`docs/master_comparison_table.csv`), plots (`docs/plots/`), error analysis & LIME explainability.
- **Person 5 (Amr):** Stage 4 & 5 — FastAPI backend (`api/app.py`), Gradio UI (`api/ui.py`), LoRA bonus (`notebooks/07_lora_quantization_bonus.ipynb`), repo packaging.

## Setup
```bash
git lfs install
git clone https://github.com/ali-e-a/English-emotion-classification.git
cd English-emotion-classification
git lfs pull
pip install -r requirements.txt
```

## Running the API & Web UI
1. **Start FastAPI backend:**
   ```bash
   uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
   ```
   Swagger docs: `http://127.0.0.1:8000/docs`
2. **Start Gradio Web UI** (in a second terminal):
   ```bash
   python api/ui.py
   ```
   UI URL: `http://127.0.0.1:7860`

## Key Findings
- See [docs/master_comparison_table.csv](docs/master_comparison_table.csv) and [docs/plots/](docs/plots/) for full benchmark results.
- **Best Accuracy-to-Size Ratio:** `ALBERT-base-v2` (11.7M params, ~46.8 MB, 0.8911 Macro F1, ~9.2 ms/sample).
- **Common Error Patterns:** `joy` ↔ `love` semantic overlap and `surprise` → `fear` due to low class support.
