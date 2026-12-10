# Tập dữ liệu CEE đọc từ graphs.pkl, và cách gom batch theo số cặp

from __future__ import annotations
import pickle
from pathlib import Path
from src.data.paths import PROCESSED_DIR

TEN_FILE = "graphs.pkl"

# Số cặp tối đa trong một batch
SO_CAP_MOI_BATCH = 512

def tai_do_thi(duong_dan: Path | None = None) -> list[dict]:
    duong_dan = duong_dan or (PROCESSED_DIR / TEN_FILE)
    if not duong_dan.is_file():
        raise SystemExit(
            f"Chưa có {duong_dan} -- chạy 'python -m src.data.build_graph' trước."
        )
    with duong_dan.open("rb") as f:
        return pickle.load(f)

class BoDuLieuCEE:
    def __init__(
        self,
        graphs: list[dict],
        dataset: str | None = None,
        split: str | None = None,
    ) -> None:
        con = graphs
        if dataset is not None:
            con = [g for g in con if g["dataset"] == dataset]
        if split is not None:
            con = [g for g in con if g["split"] == split]
        if not con:
            raise ValueError(f"không có đồ thị nào cho {dataset}/{split}")
        self.graphs = con
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, i: int) -> dict:
        return self.graphs[i]

    @property
    def so_cap(self) -> int:
        return sum(len(g["labels"]) for g in self.graphs)

    @property
    def so_cap_duong(self) -> int:
        return sum(int(g["labels"].sum()) for g in self.graphs)

    # Tỷ lệ âm trên dương của chính tập này
    def pos_weight(self) -> float:
        duong = self.so_cap_duong
        if duong == 0:
            raise ValueError("tập không có cặp dương nào")
        return (self.so_cap - duong) / duong

    def __repr__(self) -> str:
        return (
            f"BoDuLieuCEE({self.dataset}/{self.split}: "
            f"{len(self)} đồ thị, {self.so_cap} cặp, "
            f"{self.so_cap_duong} dương)"
        )


def nhom_batch_theo_cap(bo: BoDuLieuCEE, so_cap_moi_batch: int = SO_CAP_MOI_BATCH, xao_tron: bool = False, seed: int = 42,) -> list[list[int]]:
    chi_so = list(range(len(bo)))
    if xao_tron:
        import random as _random

        _random.Random(seed).shuffle(chi_so)

    cac_batch: list[list[int]] = []
    hien_tai: list[int] = []
    dem = 0

    for i in chi_so:
        n = len(bo[i]["labels"])
        if hien_tai and dem + n > so_cap_moi_batch:
            cac_batch.append(hien_tai)
            hien_tai, dem = [], 0
        hien_tai.append(i)
        dem += n

    if hien_tai:
        cac_batch.append(hien_tai)
    return cac_batch


def kiem_tra() -> None:
    graphs = tai_do_thi()

    tong_cap = 0
    for dataset, split in (("dailydialog", "train"), ("dailydialog", "valid"),
                           ("dailydialog", "test"), ("iemocap", "test")):
        bo = BoDuLieuCEE(graphs, dataset, split)
        print(" ", bo, f"pos_weight={bo.pos_weight():.3f}")
        tong_cap += bo.so_cap

        batches = nhom_batch_theo_cap(bo)
        phang = [i for b in batches for i in b]
        assert sorted(phang) == list(range(len(bo))), "mất hoặc lặp đồ thị"
        for b in batches:
            n = sum(len(bo[i]["labels"]) for i in b)
            assert n <= SO_CAP_MOI_BATCH or len(b) == 1, f"batch {n} cặp"
        lon_nhat = max(sum(len(bo[i]["labels"]) for i in b) for b in batches)
        print(f"    {len(batches)} batch, lớn nhất {lon_nhat} cặp")

    assert tong_cap == 47465, f"tổng cặp = {tong_cap}, mong đợi 47.465"
    print("\nkiem_tra(): ĐẠT -- tổng 47.465 cặp, không mất đồ thị nào")


if __name__ == "__main__":
    kiem_tra()
