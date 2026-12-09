"""Gộp kết quả nhiều seed thành trung bình kèm độ lệch chuẩn.

Lý do cần file này: chênh lệch giữa các phương pháp top trên RECCON nhỏ hơn
độ lệch giữa các lần chạy. Báo cáo một con số từ một seed duy nhất rồi kết
luận "đồ thị tốt hơn baseline 0,5 điểm" là kết luận không có cơ sở. TSAM,
KBCIN và ECGN đều báo trung bình 5 lần chạy -- dự án này làm theo.

Đọc mọi experiments/runs/*/metrics.json, gom theo tên mô hình, xuất:
  - results/tables/ket_qua.csv
  - results/tables/ket_qua.tex   (bảng cho Chương 5)

Chạy từ gốc repo::

    python -m src.evaluation.aggregate
    python -m src.evaluation.aggregate --runs experiments/runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.paths import RUNS_DIR, TABLES_DIR

#: Tên hiển thị trong báo cáo, theo thứ tự muốn trình bày.
TEN_HIEN_THI = {
    "heuristic": "Heuristic (câu đích + liền trước)",
    "flat": "RoBERTa-base phẳng (không đồ thị)",
    "no_gnn": "Ablation: bỏ khối GNN",
    "merge_speaker": "Ablation: gộp cạnh người nói",
    "graph": "RoBERTa-base + RGAT 2 lớp (đề xuất)",
}
THU_TU = ["heuristic", "flat", "no_gnn", "merge_speaker", "graph"]


def doc_cac_run(goc: Path) -> pd.DataFrame:
    dong = []
    for f in sorted(goc.glob("*/metrics.json")):
        with f.open(encoding="utf-8") as fh:
            d = json.load(fh)

        # metrics.json của heuristic là một danh sách, của train.py là dict.
        if isinstance(d, list):
            for muc in d:
                if muc.get("dataset") == "dailydialog" and muc.get("split") == "test":
                    dong.append({"model": "heuristic", "seed": 0,
                                 "run": f.parent.name, **muc})
            continue

        test = d.get("test", {})
        dong.append({
            "model": d.get("model", f.parent.name),
            "seed": d.get("seed", -1),
            "run": f.parent.name,
            "valid_tot_nhat": d.get("valid_tot_nhat"),
            **{k: test[k] for k in ("pos_f1", "neg_f1", "macro_f1") if k in test},
        })

    if not dong:
        raise SystemExit(f"không tìm thấy metrics.json nào trong {goc}")
    return pd.DataFrame(dong)


def gom(df: pd.DataFrame) -> pd.DataFrame:
    cot = ["pos_f1", "neg_f1", "macro_f1"]
    g = df.groupby("model")[cot].agg(["mean", "std", "count"])

    ra = pd.DataFrame(index=g.index)
    ra["so_run"] = g[("macro_f1", "count")].astype(int)
    for c in cot:
        ra[c + "_tb"] = g[(c, "mean")] * 100
        # std của một seed duy nhất là NaN -- thay bằng 0 và để so_run nói lên.
        ra[c + "_sd"] = (g[(c, "std")] * 100).fillna(0.0)

    ra = ra.reindex([m for m in THU_TU if m in ra.index]
                    + [m for m in ra.index if m not in THU_TU])
    return ra.reset_index()


def ra_tex(ra: pd.DataFrame) -> str:
    d = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Mô hình & Số run & Pos.F1 & Neg.F1 & macro F1 \\",
        r"\midrule",
    ]
    for _, r in ra.iterrows():
        ten = TEN_HIEN_THI.get(r["model"], r["model"]).replace("_", r"\_")
        o = []
        for c in ("pos_f1", "neg_f1", "macro_f1"):
            tb, sd = r[c + "_tb"], r[c + "_sd"]
            o.append(f"{tb:.2f}" if r["so_run"] < 2
                     else f"{tb:.2f} $\\pm$ {sd:.2f}")
        d.append(f"{ten} & {int(r['so_run'])} & " + " & ".join(o) + r" \\")
    d += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(d) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    goc = Path(a.runs) if a.runs else RUNS_DIR
    thu_muc_ra = Path(a.out) if a.out else TABLES_DIR
    thu_muc_ra.mkdir(parents=True, exist_ok=True)

    df = doc_cac_run(goc)
    ra = gom(df)

    print(f"đọc {len(df)} run từ {goc}\n")
    for _, r in ra.iterrows():
        sd = "" if r["so_run"] < 2 else f" ± {r['macro_f1_sd']:.2f}"
        print(f"  {r['model']:<16} {int(r['so_run'])} run  "
              f"Pos.F1 {r['pos_f1_tb']:6.2f} | Neg.F1 {r['neg_f1_tb']:6.2f} | "
              f"macro F1 {r['macro_f1_tb']:6.2f}{sd}")

    if (ra["so_run"] < 5).any():
        thieu = ra[ra["so_run"] < 5]["model"].tolist()
        print(f"\nCẢNH BÁO: dưới 5 seed ở {thieu} -- "
              "không nên kết luận chênh lệch nhỏ từ số này.")

    ra.to_csv(thu_muc_ra / "ket_qua.csv", index=False, encoding="utf-8")
    with (thu_muc_ra / "ket_qua.tex").open("w", encoding="utf-8") as f:
        f.write(ra_tex(ra))
    print(f"\nđã ghi {thu_muc_ra / 'ket_qua.csv'} và ket_qua.tex")


if __name__ == "__main__":
    main()
