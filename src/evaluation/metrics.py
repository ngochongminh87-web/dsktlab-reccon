"""Metric cho Subtask 2 — Causal Emotion Entailment.

Khớp với `eval_classification.py` của tác giả RECCON (gốc repo declare-lab/RECCON):

- nhãn thật lấy từ cột ``labels``: 0 = không phải nguyên nhân, 1 = là nguyên nhân;
- dự đoán là ``np.argmax(model_outputs, 1)`` trên hai logit, KHÔNG có ngưỡng riêng;
- số liệu lấy từ ``sklearn.metrics.classification_report(..., digits=4)``.

Quy ước tên dùng trong báo cáo::

    Pos.F1   = F1 của lớp 1
    Neg.F1   = F1 của lớp 0
    macro F1 = (Pos.F1 + Neg.F1) / 2      # đúng bằng dòng "macro avg" của sklearn

Argmax trên hai logit tương đương ngưỡng 0,5 trên một logit qua sigmoid, nên hướng
``BCEWithLogitsLoss`` đã chốt vẫn so sánh được với con số 76,51 của bài báo.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, precision_recall_fscore_support

#: Luôn tính cả hai lớp, kể cả khi một lớp vắng mặt trong dự đoán.
CAC_LOP = [0, 1]

#: Ngưỡng trên xác suất sau sigmoid. Tương đương argmax hai logit của tác giả.
NGUONG_XAC_SUAT = 0.5


def _ve_mang_1d(x) -> np.ndarray:
    """Đổi tensor torch, pandas Series hoặc list về numpy một chiều."""
    if hasattr(x, "detach"):            # torch.Tensor
        x = x.detach().cpu().numpy()
    elif hasattr(x, "to_numpy"):        # pandas Series
        x = x.to_numpy()
    return np.asarray(x).reshape(-1)


def du_doan_tu_logit(logit, nguong: float = 0.0) -> np.ndarray:
    """Mô hình một logit kèm sigmoid, trả nhãn 0/1.

    Không gọi sigmoid: so logit với 0 tương đương so sigmoid với 0,5 nhưng
    tránh được sai số số học ở hai đầu.
    """
    return (_ve_mang_1d(logit) > nguong).astype(np.int64)


def du_doan_tu_xac_suat(xac_suat, nguong: float = NGUONG_XAC_SUAT) -> np.ndarray:
    """Đã có xác suất sau sigmoid, trả nhãn 0/1."""
    return (_ve_mang_1d(xac_suat) >= nguong).astype(np.int64)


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
    """Trả về dict số liệu của một lần đánh giá.

    Khoá: ``pos_f1``, ``neg_f1``, ``macro_f1``, ``pos_p``, ``pos_r``,
    ``neg_p``, ``neg_r``, ``so_mau``, ``so_duong_that``, ``so_duong_du_doan``.
    Mọi F1, precision, recall nằm trong khoảng 0..1 — nhân 100 để ra phần trăm
    như cách bài báo trình bày.
    """
    yt = _ve_mang_1d(y_that).astype(np.int64)
    yp = _ve_mang_1d(y_du_doan).astype(np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"lệch số mẫu: y_that {yt.shape} vs y_du_doan {yp.shape}")
    if yt.size == 0:
        raise ValueError("không có mẫu nào để đánh giá")

    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=CAC_LOP, average=None, zero_division=0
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


def bao_cao_sklearn(y_that, y_du_doan) -> str:
    """Bản báo cáo y nguyên định dạng của tác giả, để đối chiếu trực tiếp."""
    return str(
        classification_report(
            _ve_mang_1d(y_that).astype(np.int64),
            _ve_mang_1d(y_du_doan).astype(np.int64),
            labels=CAC_LOP,
            digits=4,
            zero_division=0,
        )
    )


def dong_mot_hang(so_lieu: dict, ten: str = "") -> str:
    """Một dòng gọn để ghi vào train.log."""
    return (
        f"{ten:<22} Pos.F1 {so_lieu['pos_f1'] * 100:6.2f} | "
        f"Neg.F1 {so_lieu['neg_f1'] * 100:6.2f} | "
        f"macro F1 {so_lieu['macro_f1'] * 100:6.2f} | "
        f"dự đoán dương {so_lieu['so_duong_du_doan']}/{so_lieu['so_mau']}"
    )


def kiem_tra() -> None:
    """Bốn bất biến. Chạy bằng ``python -m src.evaluation.metrics``."""
    # 1. Dự đoán hoàn hảo thì cả ba F1 bằng 1.
    yt = np.array([1, 0, 0, 1, 0])
    s = tinh_metric(yt, yt)
    assert s["pos_f1"] == 1.0 and s["neg_f1"] == 1.0 and s["macro_f1"] == 1.0

    # 2. Luôn trả lớp 0 trên tỷ lệ DD test: Pos.F1 = 0 và accuracy khớp EDA.
    yt = np.array([1] * 1767 + [0] * 5330)
    yp = np.zeros_like(yt)
    s = tinh_metric(yt, yp)
    assert s["pos_f1"] == 0.0
    assert abs(s["neg_f1"] - 0.857810) < 1e-5, s["neg_f1"]   # 2*5330/(5330+7097)
    assert abs(s["macro_f1"] - s["neg_f1"] / 2) < 1e-12
    acc = float((yp == yt).mean())
    assert abs(acc - 0.751) < 1e-3, acc                      # 75,1% trong results/tables

    # 3. Ba cách suy ra nhãn phải cho cùng kết quả.
    rng = np.random.default_rng(0)
    logit = rng.normal(size=400)
    hai_cot = np.stack([np.zeros_like(logit), logit], axis=1)
    assert np.array_equal(du_doan_tu_logit(logit), du_doan_tu_hai_logit(hai_cot))
    xac_suat = 1.0 / (1.0 + np.exp(-logit))
    assert np.array_equal(du_doan_tu_logit(logit), du_doan_tu_xac_suat(xac_suat))

    # 4. macro_f1 tự tính phải trùng dòng "macro avg" của sklearn.
    yp = (rng.normal(size=yt.size) > 0.8).astype(np.int64)
    s = tinh_metric(yt, yp)
    _, _, f1_macro_sk, _ = precision_recall_fscore_support(
        yt, yp, labels=CAC_LOP, average="macro", zero_division=0
    )
    assert abs(s["macro_f1"] - float(f1_macro_sk)) < 1e-12

    print("kiem_tra(): 4/4 bất biến ĐẠT")
    print(dong_mot_hang(s, "ví dụ ngẫu nhiên"))


if __name__ == "__main__":
    kiem_tra()
