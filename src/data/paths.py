from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RECCON_DIR = RAW_DIR / "RECCON"
ANNOT_DIR = RECCON_DIR / "data"
SUBTASK2_DIR = RECCON_DIR / "subtask2"

RESULT_DIR = PROJECT_ROOT / "results"
EXPERIMENTS_DIR = PROJECT_ROOT  / "experiments"

def annot_file(dataset: str, split: str) -> Path:
    if dataset == "iemocap":
        if split !="test":
            raise ValueError()
    elif dataset == "dailydialog":
        if split not in ("train", "dev", "test"):
            raise ValueError()
    else:
        raise ValueError()
    return ANNOT_DIR / f"{dataset}_{split}.json"

def subtask2_file(dataset: str, split: str, fold: int, context: bool) -> Path:
    mode = "with" if context else "without"
    filename = f"{dataset}_{split}_{mode}_context.csv"
    return(SUBTASK2_DIR / f"fold{fold}" / filename)

def ensure_dirs() -> None:
    for path in(PROCESSED_DIR, RESULT_DIR, EXPERIMENTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
