# Metric cho Subtask 2 — Causal Emotion Entailment.
from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, precision_recall_fscore_support

LABELS = [0, 1]

NGUONG_XAC_SUAT = 0.5

def to_1d_array(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    elif hasattr(x, "to_numpy"):
        x = x.to_numpy()
    return np.asarray(x).reshape(-1)

# Chuyển 1 logit (giá trị đầu ra thô của mô hình) thành nhãn 0 hoặc 1
def du_doan_tu_logit(logit, nguong: float = 0.0) -> np.ndarray:
    return (to_1d_array(logit) > nguong).astype(np.int64)

# Chuyển xác suất sau sigmoid thành nhãn
def du_doan_tu_xac_suat(xac_suat, nguong: float = NGUONG_XAC_SUAT) -> np.ndarray:
    """Đã có xác suất sau sigmoid, trả nhãn 0/1."""
    return (to_1d_array(xac_suat) >= nguong).astype(np.int64)

# Chuyển đầu ra gồm hai logit thành nhãn dự đoán
def du_doan_tu_hai_logit(logit_hai_cot) -> np.ndarray:
    """Đúng cách của tác giả: ``np.argmax(model_outputs, 1)``."""
    a = logit_hai_cot
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"cần mảng hình (n, 2), nhận được {a.shape}")
    return np.argmax(a, axis=1).astype(np.int64)

def tinh_metric(y_that, y_du_doan) -> dict:
    yt = to_1d_array(y_that).astype(np.int64)
    yp = to_1d_array(y_du_doan).astype(np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"lệch số mẫu: y_that {yt.shape} vs y_du_doan {yp.shape}")
    if yt.size == 0:
        raise ValueError("không có mẫu nào để đánh giá")

    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=LABELS, average=None, zero_division=0
    )
    neg_f1, pos_f1 = float(f1[0]), float(f1[1])
    return {
        "pos_f1": pos_f1,
        "neg_f1": neg_f1,
        "macro_f1": (pos_f1 + neg_f1) / 2.0,
        "pos_p": float(p[1]),
        "pos_r": float(r[1]),
        "neg_p": float(p[0]),
        "neg_r": float(r[0]),
        "so_mau": int(yt.size),
        "so_duong_that": int((yt == 1).sum()),
        "so_duong_du_doan": int((yp == 1).sum()),
    }

# Tạo báo cáo đánh giá đầy đủ theo định dạng của sklearn
def bao_cao_sklearn(y_that, y_du_doan) -> str:
    return str(
        classification_report(
            to_1d_array(y_that).astype(np.int64),
            to_1d_array(y_du_doan).astype(np.int64),
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )

def dong_mot_hang(so_lieu: dict, ten: str = "") -> str:
    return (
        f"{ten:<22} Pos.F1 {so_lieu['pos_f1'] * 100:6.2f} | "
        f"Neg.F1 {so_lieu['neg_f1'] * 100:6.2f} | "
        f"macro F1 {so_lieu['macro_f1'] * 100:6.2f} | "
        f"dự đoán dương {so_lieu['so_duong_du_doan']}/{so_lieu['so_mau']}"
    )

def kiem_tra() -> None:
    # Dự đoán hoàn hảo
    yt = np.array([1, 0, 0, 1, 0])
    s = tinh_metric(yt, yt)
    assert s["pos_f1"] == 1.0 and s["neg_f1"] == 1.0 and s["macro_f1"] == 1.0

    # Mô hình luôn dự đoán nhãn 0
    yt = np.array([1] * 1767 + [0] * 5330)
    yp = np.zeros_like(yt)
    s = tinh_metric(yt, yp)
    assert s["pos_f1"] == 0.0
    assert abs(s["neg_f1"] - 0.857810) < 1e-5, s["neg_f1"]
    assert abs(s["macro_f1"] - s["neg_f1"] / 2) < 1e-12
    acc = float((yp == yt).mean())
    assert abs(acc - 0.751) < 1e-3, acc

    # 3 cách chuyển logit thành nhãn
    rng = np.random.default_rng(0)
    logit = rng.normal(size=400)
    hai_cot = np.stack([np.zeros_like(logit), logit], axis=1)
    assert np.array_equal(du_doan_tu_logit(logit), du_doan_tu_hai_logit(hai_cot))
    xac_suat = 1.0 / (1.0 + np.exp(-logit))
    assert np.array_equal(du_doan_tu_logit(logit), du_doan_tu_xac_suat(xac_suat))

    # So sánh Macro Macro F1 với sklearn
    yp = (rng.normal(size=yt.size) > 0.8).astype(np.int64)
    s = tinh_metric(yt, yp)
    _, _, f1_macro_sk, _ = precision_recall_fscore_support(
        yt, yp, labels=LABELS, average="macro", zero_division=0
    )
    assert abs(s["macro_f1"] - float(f1_macro_sk)) < 1e-12

    print("kiem_tra(): 4/4 bất biến ĐẠT")
    print(dong_mot_hang(s, "ví dụ ngẫu nhiên"))

if __name__ == "__main__":
    kiem_tra()
