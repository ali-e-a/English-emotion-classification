# English Emotion Classification (6-Class NLP Benchmark)

Comparative study of **TF-IDF + Logistic Regression** vs. **5 Fine-Tuned Transformers** (`DistilBERT`, `BERT-base`, `RoBERTa-base`, `ALBERT-base-v2`, `DeBERTa-v3-small`) on the `dair-ai/emotion` dataset, with **LIME explainability**, **LoRA fine-tuning**, and a **FastAPI + Gradio** deployment.

## Team & Stage Ownership
- **Person 1 (Ali Mohamed):** Stage 1 — Data acquisition, cleaning, locked splits (`GLOBAL_SEED=42`), TF-IDF baseline.
- **Person 2 (Abdelrahman):** Stage 2A — `DistilBERT` & `BERT-base` fine-tuning.
- **Person 3 (Omar Hany):** Stage 2B — `RoBERTa-base`, `ALBERT-base-v2`, & `DeBERTa-v3-small` fine-tuning.
- **Person 4 (Ali Ashraf):** Stage 3 — Master evaluation (`docs/master_comparison_table.csv`), plots (`docs/plots/`), error analysis & LIME explainability.
- **Person 5 (Amr):** Stage 4 & 5 — FastAPI backend (`app.py`), Gradio UI (`ui.py`), LoRA bonus (`07_lora_quantization_bonus.ipynb`), repo packaging.

## Setup
```bash
git lfs install
git clone https://github.com/ali-e-a/English-emotion-classification.git
cd English-emotion-classification
git lfs pull
pip install -r requirements.txt
```

## Running the notebooks

After setup, start JupyterLab from the repository root.

```bash
python -m pip install jupyterlab accelerate sentencepiece protobuf
python -m jupyterlab
```

Run each notebook from top to bottom in this order:

1. [`00_eda_preprocessing_baseline.ipynb`](notebooks/00_eda_preprocessing_baseline.ipynb) prepares the shared splits and runs the baseline. Before running its first cell, check that the kernel's working directory is the repository root. If it opens in `notebooks/`, run `%cd ..` in the kernel first.
2. [`01_distilbert (2).ipynb`](notebooks/01_distilbert%20%282%29.ipynb) fine-tunes and evaluates DistilBERT.
3. [`02_bert_base.ipynb`](notebooks/02_bert_base.ipynb) fine-tunes and evaluates BERT-base.
4. [`03_roberta.ipynb`](notebooks/03_roberta.ipynb) fine-tunes and evaluates RoBERTa.
5. [`04_albert.ipynb`](notebooks/04_albert.ipynb) fine-tunes and evaluates ALBERT. Run it in Google Colab with a GPU runtime.
6. [`05_deberta.ipynb`](notebooks/05_deberta.ipynb) fine-tunes and evaluates DeBERTa. Run it in Google Colab with a GPU runtime. Extract the ZIPs produced by steps 5 and 6 into your evaluation checkout so their files land in `models/` and `docs/`.
7. [`06_master_evaluation_explainability.ipynb`](notebooks/06_master_evaluation_explainability.ipynb) compares the models and generates plots and LIME examples. Before running the comparison, make sure the notebooks' evaluation JSONs are in `docs/` and their saved checkpoints are in `models/`. If you are using the published results, download the [DistilBERT checkpoint](https://drive.google.com/uc?id=1c2aNQH0DmVaE-kqFFlaR0IZ9g2BcWPzc) and [BERT-base checkpoint](https://drive.google.com/uc?id=16Dw0m6bgrhPrWr8xeyroNs-eHip856cr) referenced by the notebook. Extract them into `models/` before running the main analysis sections. The trailing Colab helper cells are for downloading and moving temporary checkpoints.
8. Optional: Run [`07_lora_quantization_bonus.ipynb`](07_lora_quantization_bonus.ipynb) in a fresh Colab GPU runtime. Its first cell clones the repo and enters the checkout.

## Running the API & Web UI

Run both commands from the repository root. The backend currently looks for `models/` one level above `app.py`. To serve predictions from a standard checkout, the backend's model path needs to point to the repository's `models/` directory.

1. Start the FastAPI backend.
   ```bash
   python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```
   Swagger UI is at `http://127.0.0.1:8000/docs`.
2. Start the Gradio UI from the repository root in a second terminal.
   ```bash
   python ui.py
   ```
   The UI is at `http://127.0.0.1:7860`.

## Key Findings
- See [docs/master_comparison_table.csv](docs/master_comparison_table.csv) and [docs/plots/](docs/plots/) for full benchmark results.
- **Best Accuracy-to-Size Ratio:** `ALBERT-base-v2` (11.7M params, ~46.8 MB, 0.8911 Macro F1, ~9.2 ms/sample).
- **Common Error Patterns:** `joy` ↔ `love` semantic overlap and `surprise` → `fear` due to low class support.
