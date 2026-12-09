"""M26 -- Unit test cho build_pairs và build_graph.

Chạy không cần dữ liệu thật: dùng một hội thoại dựng tay mà ta BIẾT TRƯỚC
đáp án, nên test này bắt được lỗi logic ngay cả khi dữ liệu thật thay đổi.

Chạy từ gốc repo:
    pytest tests/test_graph.py -v
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.build_graph import REL_TO_ID, dung_mot_do_thi, kiem_tra
from src.data.build_pairs import la_cau_dich, pairs_cua_mot_hoi_thoai


def utt(turn, speaker, emotion, cause_turns, cause_types=None, latent=False):
    return {
        "turn": turn,
        "speaker": speaker,
        "utterance": f"u{turn}",
        "emotion": emotion,
        "cause_turns": list(cause_turns),
        "cause_spans": ["x"] * len(cause_turns),
        "cause_types": cause_types or [],
        "has_latent": latent,
        "latent_only": latent and not cause_turns,
    }


@pytest.fixture
def hoi_thoai():
    """Sáu phát ngôn, cài sẵn cả bốn ca cần kiểm:

      1 A trung tính                      -> không phải câu đích
      2 B trung tính                      -> không phải câu đích
      3 A vui,   nguyên nhân [1, 3]       -> câu đích, 3 ứng viên, nhãn 1/0/1
      4 B giận,  nguyên nhân [5]          -> câu đích, nhưng nguyên nhân nằm
                                             SAU nên 4 ứng viên đều nhãn 0
      5 A buồn,  chỉ nguyên nhân tiềm ẩn  -> bị loại (latent_only)
      6 B sợ,    không có trường nào      -> bị loại (29 câu RECCON-IE)
    """
    return {
        "conv_id": "c1", "dataset": "dailydialog", "split": "train",
        "utterances": [
            utt(1, "A", "neutral", []),
            utt(2, "B", "neutral", []),
            utt(3, "A", "happiness", [1, 3]),
            utt(4, "B", "anger", [5]),
            utt(5, "A", "sadness", [], ["latent"], latent=True),
            utt(6, "B", "fear", []),
        ],
    }


# ----------------------------------------------------------- chọn câu đích

def test_cau_trung_tinh_khong_phai_cau_dich():
    assert not la_cau_dich(utt(1, "A", "neutral", []))


def test_cau_latent_only_bi_loai():
    assert not la_cau_dich(utt(5, "A", "sadness", [], ["latent"], latent=True))


def test_cau_khong_co_nguyen_nhan_nao_bi_loai():
    """29 câu RECCON-IE thuộc nhóm này -- xem check_pairs.py."""
    assert not la_cau_dich(utt(6, "B", "fear", []))


def test_cau_co_nguyen_nhan_hien_la_cau_dich():
    assert la_cau_dich(utt(3, "A", "happiness", [1, 3]))


# ----------------------------------------------------------------- dựng cặp

def test_chon_dung_cau_dich(hoi_thoai):
    rows, _ = pairs_cua_mot_hoi_thoai(hoi_thoai)
    df = pd.DataFrame(rows)
    # Câu 5 (latent_only) và câu 6 (không có nguyên nhân nào) phải vắng mặt.
    assert sorted(set(df["target_turn"])) == [3, 4]


def test_so_cap_va_nhan(hoi_thoai):
    rows, bo_qua = pairs_cua_mot_hoi_thoai(hoi_thoai)
    df = pd.DataFrame(rows)

    assert len(df) == 3 + 4          # câu 3 có 3 ứng viên, câu 4 có 4

    t3 = df[df["target_turn"] == 3].sort_values("cand_turn")
    assert t3["label"].tolist() == [1, 0, 1]

    # Nguyên nhân duy nhất của câu 4 nằm ở câu 5 -- sau nó, nên không dựng
    # được cặp dương nào, và phải bị đếm vào bo_qua.
    t4 = df[df["target_turn"] == 4]
    assert t4["label"].tolist() == [0, 0, 0, 0]
    assert bo_qua == 1


def test_khoang_cach_va_quan_he(hoi_thoai):
    rows, _ = pairs_cua_mot_hoi_thoai(hoi_thoai)
    df = pd.DataFrame(rows)
    t3 = df[df["target_turn"] == 3].set_index("cand_turn")

    assert t3.loc[1, "distance"] == 2 and t3.loc[1, "relation"] == "intra"
    assert t3.loc[2, "distance"] == 1 and t3.loc[2, "relation"] == "inter"
    assert t3.loc[3, "distance"] == 0 and t3.loc[3, "relation"] == "self"


def test_khong_co_ung_vien_sau_cau_dich(hoi_thoai):
    rows, _ = pairs_cua_mot_hoi_thoai(hoi_thoai)
    df = pd.DataFrame(rows)
    assert (df["cand_turn"] <= df["target_turn"]).all()


# --------------------------------------------------------------- dựng đồ thị

@pytest.fixture
def do_thi(hoi_thoai):
    rows, _ = pairs_cua_mot_hoi_thoai(hoi_thoai)
    return dung_mot_do_thi(hoi_thoai, pd.DataFrame(rows))


def test_so_canh_dung_cong_thuc(do_thi):
    n = do_thi["n_nodes"]
    assert n == 6
    assert len(do_thi["edge_type"]) == n * (n + 1) // 2 == 21


def test_so_canh_tu_vong_bang_so_dinh(do_thi):
    n_self = int((do_thi["edge_type"] == REL_TO_ID["self"]).sum())
    assert n_self == do_thi["n_nodes"]


def test_khong_co_canh_tu_tuong_lai_ve_qua_khu(do_thi):
    src, dst = do_thi["edge_index"]
    assert (src <= dst).all()


def test_chi_muc_cap_tro_dung_dinh(do_thi):
    # turn 3 -> chỉ mục 2, turn 4 -> chỉ mục 3 (0-based).
    assert do_thi["target_idx"].tolist() == [2, 2, 2, 3, 3, 3, 3]
    assert do_thi["cand_idx"].tolist() == [0, 1, 2, 0, 1, 2, 3]
    assert do_thi["labels"].tolist() == [1, 0, 1, 0, 0, 0, 0]


def test_kiem_tra_bat_duoc_do_thi_hong(do_thi):
    hong = dict(do_thi)
    hong["edge_index"] = do_thi["edge_index"][::-1]   # đảo chiều mọi cạnh
    with pytest.raises(ValueError, match="tương lai"):
        kiem_tra(hong)
