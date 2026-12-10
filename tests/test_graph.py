# Unit test cho build_pairs và build_graph.

from __future__ import annotations

import pandas as pd
import pytest

from src.data.build_graph import REL_TO_ID, build_a_graph, kiem_tra
from src.data.build_pairs import target_utt, pairs_of_utt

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

def test_cau_trung_tinh_khong_phai_cau_dich():
    assert not target_utt(utt(1, "A", "neutral", []))

def test_cau_latent_only_bi_loai():
    assert not target_utt(utt(5, "A", "sadness", [], ["latent"], latent=True))

def test_cau_khong_co_nguyen_nhan_nao_bi_loai():
    assert not target_utt(utt(6, "B", "fear", []))

def test_cau_co_nguyen_nhan_hien_target_utt():
    assert target_utt(utt(3, "A", "happiness", [1, 3]))

# Dựng cặp
def test_chon_dung_cau_dich(hoi_thoai):
    rows, _ = pairs_of_utt(hoi_thoai)
    df = pd.DataFrame(rows)
    assert sorted(set(df["target_turn"])) == [3, 4]


def test_so_cap_va_nhan(hoi_thoai):
    rows, bo_qua = pairs_of_utt(hoi_thoai)
    df = pd.DataFrame(rows)

    assert len(df) == 3 + 4

    t3 = df[df["target_turn"] == 3].sort_values("cand_turn")
    assert t3["label"].tolist() == [1, 0, 1]
    t4 = df[df["target_turn"] == 4]
    assert t4["label"].tolist() == [0, 0, 0, 0]
    assert bo_qua == 1


def test_khoang_cach_va_quan_he(hoi_thoai):
    rows, _ = pairs_of_utt(hoi_thoai)
    df = pd.DataFrame(rows)
    t3 = df[df["target_turn"] == 3].set_index("cand_turn")

    assert t3.loc[1, "distance"] == 2 and t3.loc[1, "relation"] == "intra"
    assert t3.loc[2, "distance"] == 1 and t3.loc[2, "relation"] == "inter"
    assert t3.loc[3, "distance"] == 0 and t3.loc[3, "relation"] == "self"


def test_khong_co_ung_vien_sau_cau_dich(hoi_thoai):
    rows, _ = pairs_of_utt(hoi_thoai)
    df = pd.DataFrame(rows)
    assert (df["cand_turn"] <= df["target_turn"]).all()


# Dựng đồ thị

@pytest.fixture
def do_thi(hoi_thoai):
    rows, _ = pairs_of_utt(hoi_thoai)
    return build_a_graph(hoi_thoai, pd.DataFrame(rows))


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
    assert do_thi["target_idx"].tolist() == [2, 2, 2, 3, 3, 3, 3]
    assert do_thi["cand_idx"].tolist() == [0, 1, 2, 0, 1, 2, 3]
    assert do_thi["labels"].tolist() == [1, 0, 1, 0, 0, 0, 0]


def test_kiem_tra_bat_duoc_do_thi_hong(do_thi):
    hong = dict(do_thi)
    hong["edge_index"] = do_thi["edge_index"][::-1]
    with pytest.raises(ValueError, match="tương lai"):
        kiem_tra(hong)


if __name__ == "__main__":
    # Cho phép chạy bằng `python -m tests.test_graph` (từ gốc repo).
    raise SystemExit(pytest.main([__file__, "-v"]))
