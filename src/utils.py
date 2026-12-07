import re
import pandas as pd

def clean_text(text: str) -> str:
    """Clean input text by removing extra whitespace and normalizing characters."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,!?\'"-]', '', text)
    return text

def load_splits(splits_dir: str = "data/splits"):
    """Load train, validation, and test CSV splits cleanly."""
    train_df = pd.read_csv(f"{splits_dir}/train.csv", encoding="utf-8")
    val_df = pd.read_csv(f"{splits_dir}/val.csv", encoding="utf-8")
    test_df = pd.read_csv(f"{splits_dir}/test.csv", encoding="utf-8")
    return train_df, val_df, test_df
