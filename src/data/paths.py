from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if not (PROJECT_ROOT / "requirements.txt").is_file():
    raise RuntimeError(
        f"PROJECT_ROOT={str(PROJECT_ROOT)!r} doesn't exist in original repo "
        "(cannot find requirements.txt). Are paths.py changed? "
        "If true, fix index in parents[...]."
    )
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RECCON_DIR = RAW_DIR / "RECCON"
RECCON_DATA_DIR = RECCON_DIR / "data"

ANNOT_DIR = RECCON_DATA_DIR / "original_annotation"
SUBTASK1_DIR = RECCON_DATA_DIR / "subtask1"
SUBTASK2_DIR = RECCON_DATA_DIR / "subtask2"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"

CONFIGS_DIR = PROJECT_ROOT / "configs"
REPORT_DIR = PROJECT_ROOT / "report"

DATASETS = ("dailydialog", "iemocap")

DD_SPLITS = ("train", "valid", "test")
IEMOCAP_SPLITS = ("test",)

FOLDS = (1, 2, 3)


def check_dataset_split(dataset: str, split: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"dataset={dataset!r} is invalid, it must belong to {DATASETS}")
    allowed = DD_SPLITS if dataset == "dailydialog" else IEMOCAP_SPLITS
    if split not in allowed:
        raise ValueError(
            f"dataset={dataset!r} has only split belonging to {allowed}, "
            f"receive split={split!r}"
        )


def annot_file(dataset: str, split: str) -> Path:
    check_dataset_split(dataset, split)
    return ANNOT_DIR / f"{dataset}_{split}.json"


def subtask2_file(dataset: str, split: str, fold: int, context: bool) -> Path:
    check_dataset_split(dataset, split)
    if fold not in FOLDS:
        raise ValueError(f"fold={fold!r} is invalid, it must belong to {FOLDS}")

    mode = "with" if context else "without"
    filename = f"{dataset}_classification_{split}_{mode}_context.csv"
    return SUBTASK2_DIR / f"fold{fold}" / filename


def ensure_dirs() -> None:
    for path in (PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)
# parents=True  : tạo luôn thư mục cha còn thiếu (results trước results/figures)
# exist_ok=True : không báo lỗi nếu thư mục đã tồn tại (chạy lần 2 không crash)