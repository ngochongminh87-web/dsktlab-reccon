DD_EMOTION_MAP = {
    "happy": "happiness",
    "happines": "happiness",
    "excited": "happiness",
    "sad": "sadness",
    "angry": "anger",
    "surprised": "surprise",
}
DD_CANONICAL = frozenset(
    {"neutral", "happiness", "sadness", "anger", "surprise", "fear", "disgust"}
)
IEMOCAP_CANONICAL = frozenset(
    {"neutral", "happy", "sad", "angry", "excited", "frustrated"}
)

CANONICAL = {
    "dailydialog": DD_CANONICAL,
    "iemocap": IEMOCAP_CANONICAL,
}

#label: nhãn cảm xúc
#dataset: tên dataset
def normalize_emotion(label: str, dataset: str) -> str:
    if dataset not in CANONICAL:
        raise ValueError(f"dataset={dataset!r} invalid, it must belong to {tuple(CANONICAL)}")

    if dataset == "dailydialog":
        label = DD_EMOTION_MAP.get(label, label)
      
    if label not in CANONICAL[dataset]:
        raise ValueError(
            f"Label {label!r} is not belong to {dataset} "
            f"{sorted(CANONICAL[dataset])}"
    )
    return label
