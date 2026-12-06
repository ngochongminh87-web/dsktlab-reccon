from __future__ import annotations
import re
import pandas as pd
from src.data.paths import subtask2_file

PAIR_ID_PATTERN = re.compile(
    r"^(?P<dataset>dailydialog|iemocap)_"
    r"(?P<conv_id>.+?)_utt_(?P<target_turn>\d+)_"
    r"(?P<label>true|impossible)_cause_utt_(?P<cand_turn>\d+)"
    r"(?:_span_(?P<span_idx>\d+))?$"
)

SEP = " <SEP> "

PAIR_KEY = ["dataset", "conv_id", "target_turn", "cand_turn"]

SPAN_LEVEL_COLUMNS = [
    "dataset",
    "conv_id",
    "target_turn",
    "cand_turn",
    "label",
    "span_idx",
    "emotion",
    "target_text",
    "cand_text",
    "context_text",
    "raw_id",
]


def parse_pair_id(pair_id: str) -> dict:
    match = PAIR_ID_PATTERN.match(pair_id)
    if match is None:
        raise ValueError(f"Cannot parse id={pair_id!r} by PAIR_ID_PATTERN")

    g = match.groupdict()
    return {
        "dataset": g["dataset"],
        "conv_id": g["conv_id"],
        "target_turn": int(g["target_turn"]),
        "cand_turn": int(g["cand_turn"]),
        "label": 1 if g["label"] == "true" else 0,
        "span_idx": int(g["span_idx"]) if g["span_idx"] is not None else None,
    }


def split_text(text: str, context: bool) -> tuple[str, str, str, str | None]:
    parts = text.split(SEP)
    expected = 4 if context else 3
    if len(parts) != expected:
        raise ValueError(
            f"Expected {expected} segments when context={context}, but got "
            f"{len(parts)} segments. Was the wrong context flag passed, or does the data "
            f"contain the delimiter {SEP!r} inside an utterance?"
        )

    if context:
        emotion, target_text, cand_text, context_text = parts
    else:
        emotion, target_text, cand_text = parts
        context_text = None
    return emotion, target_text, cand_text, context_text


def load_subtask2(dataset: str, split: str, fold: int, context: bool = True) -> pd.DataFrame:
    path = subtask2_file(dataset, split, fold, context)
    df = pd.read_csv(path, encoding="utf-8", index_col=0)

    expected_cols = {"text", "labels", "id"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: miss column {sorted(missing)}")

    records: list[dict] = []
    for raw_id, text, label_col in zip(df["id"], df["text"], df["labels"]):
        meta = parse_pair_id(raw_id)
        if int(label_col) != meta["label"]:
            raise ValueError(
                f"{path.name}: id={raw_id!r} map to label {meta['label']} but "
                f"the labels column specified {label_col!r}"
            )
        if meta["dataset"] != dataset:
            raise ValueError(
                f"{path.name}: id={raw_id!r} belongs to {meta['dataset']!r} but "
                f"reading file {dataset!r}"
            )

        emotion, target_text, cand_text, context_text = split_text(text, context)

        records.append(
            {
                **meta,
                "emotion": emotion,
                "target_text": target_text,
                "cand_text": cand_text,
                "context_text": context_text,
                "raw_id": raw_id,
            }
        )

    return pd.DataFrame.from_records(records, columns=SPAN_LEVEL_COLUMNS)


def to_pair_level(df: pd.DataFrame) -> pd.DataFrame:
    n_labels = df.groupby(PAIR_KEY, sort=False)["label"].nunique()
    conflicting = n_labels[n_labels > 1]
    if len(conflicting) > 0:
        raise ValueError(
            f"{len(conflicting)} pairs have both positive and negative label, for instance: "
            f"{conflicting.index[0]}"
        )

    n_spans = (
        df.groupby(PAIR_KEY, sort=False).size().rename("n_spans").reset_index()
    )

    pairs = df.drop_duplicates(subset=PAIR_KEY, keep="first").drop(
        columns=["span_idx"]
    )
    return pairs.merge(n_spans, on=PAIR_KEY, how="left", validate="one_to_one")
