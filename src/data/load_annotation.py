from __future__ import annotations
import json
from collections.abc import Iterator
from src.data.normalize import normalize_emotion
from src.data.paths import DATASETS, DD_SPLITS, IEMOCAP_SPLITS, annot_file

KEY_EVIDENCE = "expanded emotion cause evidence"
KEY_CAUSAL_SPAN = "expanded emotion cause span"
KEY_TYPE = "type"
LATENT_SENTINEL = "b"
LATENT_TYPE = "latent"


def parse_utterance(raw: dict, dataset: str, conv_id: str) -> dict:
    raw_evidence = list(raw.get(KEY_EVIDENCE, []))
    raw_spans = list(raw.get(KEY_CAUSAL_SPAN, []))
    cause_types = list(raw.get(KEY_TYPE, []))

    if len(raw_evidence) != len(raw_spans):
        raise ValueError(
            f"{conv_id} turn={raw.get('turn')!r}: the number of evidence "
            f"({len(raw_evidence)}) is different with the number of spans ({len(raw_spans)}) — "
            "if mapping 1:1 is violated"
        )

    cause_turns: list[int] = []
    cause_spans: list[str] = []
    n_latent_markers = 0
    
    for evidence, span in zip(raw_evidence, raw_spans):
        if isinstance(evidence, int):
            cause_turns.append(evidence)
            cause_spans.append(span)
        elif evidence == LATENT_SENTINEL:
            n_latent_markers += 1
        else:
            raise ValueError(
                f"{conv_id} turn={raw.get('turn')!r}: strange evidence value"
                f"{evidence!r} (type {type(evidence).__name__}). Only accepting "
                f"integer or lantent sentinel {LATENT_SENTINEL!r}."
            )

    has_latent_type = LATENT_TYPE in cause_types
    has_latent_marker = n_latent_markers > 0

    if has_latent_type != has_latent_marker:
        raise ValueError(
            f"{conv_id} turn={raw.get('turn')!r}: label type 'latent'="
            f"{has_latent_type} but latent sentinel {LATENT_SENTINEL!r}="
            f"{n_latent_markers}. Two indicator must match."
        )

    return {
        "turn": int(raw["turn"]),
        "speaker": raw["speaker"],
        "utterance": raw["utterance"],
        "emotion": normalize_emotion(raw["emotion"], dataset),
        "cause_turns": cause_turns,
        "cause_spans": cause_spans,
        "cause_types": cause_types,
        "has_latent": has_latent_type,
        "latent_only": has_latent_type and not cause_turns,
    }


def load_annotation(dataset: str, split: str) -> list[dict]:
    path = annot_file(dataset, split)
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)

    dialogues: list[dict] = []
    for conv_id, outer in raw.items():
        if len(outer) != 1:
            raise ValueError(
                f"{path.name}: dialogue {conv_id!r} has {len(outer)} utterance blocks, expected exactly 1." 
                "Need to review the meaning of this nested structure."
            )

        dialogues.append(
            {
                "conv_id": conv_id,
                "dataset": dataset,
                "split": split,
                "utterances": [
                    parse_utterance(u, dataset, conv_id) for u in outer[0]
                ],
            }
        )
    return dialogues


def load_all_annotations() -> list[dict]:
    dialogues: list[dict] = []
    for dataset in DATASETS:
        splits = DD_SPLITS if dataset == "dailydialog" else IEMOCAP_SPLITS
        for split in splits:
            dialogues.extend(load_annotation(dataset, split))
    return dialogues


def iter_utterances(dialogues: list[dict]) -> Iterator[tuple[dict, dict]]:
    for dialogue in dialogues:
        for utterance in dialogue["utterances"]:
            yield dialogue, utterance
