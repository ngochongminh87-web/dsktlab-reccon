"""Sinh toàn bộ bảng LaTeX từ CSV và copy hình PDF vào report/.

Chạy từ gốc repo:
    python -m src.report.make_report_assets

Nguyên tắc: KHÔNG bao giờ gõ số vào file .tex bằng tay. Mọi số trong
báo cáo đều sinh từ CSV trong results/tables/, nên sửa CSV là bảng tự đúng.
"""

from __future__ import annotations

import shutil

import pandas as pd

from src.data.paths import FIGURES_DIR, REPORT_DIR, TABLES_DIR

TEX_TABLES_DIR = REPORT_DIR / "tables"
TEX_FIGURES_DIR = REPORT_DIR / "figures"

TEN_BO = {"dailydialog": "RECCON-DD", "iemocap": "RECCON-IE"}

TEN_CAM_XUC = {
    "neutral": "trung tính",
    "happiness": "vui",
    "happy": "vui",
    "excited": "háo hức",
    "surprise": "ngạc nhiên",
    "anger": "tức giận",
    "angry": "tức giận",
    "sadness": "buồn",
    "sad": "buồn",
    "disgust": "ghê tởm",
    "fear": "sợ",
    "frustrated": "bất lực",
}

TEN_LOAI = {
    "no-context": "no-context",
    "inter-personal": "inter-personal",
    "self-contagion": "self-contagion",
    "hybrid": "hybrid",
    "latent": "latent",
}


# ---------------------------------------------------------------- tiện ích

def doc(ten_file: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / ten_file)


def phan_tram(x: float) -> str:
    return f"{x * 100:.1f}".replace(".", ",")


def so(x) -> str:
    """36900 -> 36.900 (dấu phân cách nghìn kiểu Việt Nam)."""
    return f"{int(x):,}".replace(",", ".")


def ghi(ten_file: str, noi_dung: str) -> None:
    duong = TEX_TABLES_DIR / ten_file
    duong.write_text(noi_dung, encoding="utf-8")
    print(f"  report/tables/{ten_file}")


def bang(cot_spec: str, tieu_de: str, nhan: str, header: str,
         dong: list[str], chu_thich: str = "") -> str:
    """Dựng một môi trường table hoàn chỉnh."""
    phan_chu_thich = (
        f"\n\n  \\vspace{{2pt}}\n  \\footnotesize {chu_thich}" if chu_thich else ""
    )
    than = "".join(
        f"    {d}\n" if d.strip().startswith("\\midrule") else f"    {d} \\\\\n"
        for d in dong
    )
    return (
        "% File này do src/report/make_report_assets.py sinh ra. KHÔNG sửa tay.\n"
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        f"  \\caption{{{tieu_de}}}\n"
        f"  \\label{{{nhan}}}\n"
        "  \\small\n"
        f"  \\begin{{tabular}}{{{cot_spec}}}\n"
        "    \\toprule\n"
        f"    {header} \\\\\n"
        "    \\midrule\n"
        + than
        + "    \\bottomrule\n"
        "  \\end{tabular}"
        + phan_chu_thich
        + "\n\\end{table}\n"
    )


# ---------------------------------------------------------------- từng bảng

def bang_quy_mo() -> None:
    df = doc("scale.csv")
    dong = []
    for _, r in df.iterrows():
        ten = str(r["dataset"])
        if ten.startswith("TONG"):
            dong.append("\\midrule")
            ten = "\\textbf{Tổng RECCON-DD}"
        elif "/" in ten:
            bo, split = ten.split("/", 1)
            ten = f"{TEN_BO[bo]} / {split}"
        dong.append(" & ".join([
            ten,
            so(r["number_of_dialogues"]),
            so(r["utterances"]),
            so(r["neutral_utterances"]),
            so(r["target_utterances"]),
            so(r["causal_utterances"]),
            so(r["latent_utterances"]),
        ]))
    ghi("tab_scale.tex", bang(
        "lrrrrrr",
        "Quy mô dữ liệu RECCON theo từng tập.",
        "tab:scale",
        "Tập & H.thoại & Câu & Trung tính & Có cảm xúc & Có ng.nhân & Tiềm ẩn",
        dong,
        "\\textit{Có ng.nhân}: câu có cảm xúc và có ít nhất một nguyên nhân hiện. "
        "\\textit{Tiềm ẩn}: câu chỉ có nguyên nhân tiềm ẩn (ký hiệu \\texttt{'b'}), "
        "bị loại khỏi CEE.",
    ))


def bang_cam_xuc() -> None:
    df = doc("labels.csv")
    dong = []
    for bo, phan in df.groupby("dataset", sort=False):
        dong.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{TEN_BO[bo]}}}}}")
        for _, r in phan.iterrows():
            e = r["emotion"]
            dong.append(" & ".join([
                f"\\quad \\texttt{{{e}}}",
                TEN_CAM_XUC.get(e, e),
                so(r["count"]),
                phan_tram(r["ratio"]),
            ]))
    ghi("tab_labels.tex", bang(
        "llrr",
        "Phân bố cảm xúc sau khi chuẩn hoá nhãn.",
        "tab:labels",
        "Nhãn & Nghĩa & Số câu & Tỷ lệ (\\%)",
        dong,
        "Nhãn RECCON-DD đã hợp nhất \\texttt{happy}, \\texttt{happines}, "
        "\\texttt{excited} $\\rightarrow$ \\texttt{happiness}; \\texttt{sad} "
        "$\\rightarrow$ \\texttt{sadness}; \\texttt{angry} $\\rightarrow$ "
        "\\texttt{anger}; \\texttt{surprised} $\\rightarrow$ \\texttt{surprise}. "
        "Phép hợp nhất này tái lập đúng Bảng 2 của bài báo gốc.",
    ))


def bang_loai_nguyen_nhan() -> None:
    df = doc("cause_types.csv")
    thu_tu = ["no-context", "inter-personal", "self-contagion", "hybrid", "latent"]
    tra = {bo: phan.set_index("cause_type") for bo, phan in df.groupby("dataset")}
    dong = []
    for loai in thu_tu:
        o = [TEN_LOAI[loai]]
        for bo in ("dailydialog", "iemocap"):
            r = tra[bo].loc[loai]
            o += [so(r["count"]), phan_tram(r["ratio"])]
        dong.append(" & ".join(o))
    ghi("tab_cause_types.tex", bang(
        "lrrrr",
        "Phân bố năm loại nguyên nhân.",
        "tab:cause-types",
        "Loại & \\multicolumn{2}{c}{RECCON-DD} & \\multicolumn{2}{c}{RECCON-IE} \\\\\n"
        "    & Số & \\% & Số & \\%",
        dong,
        "Loại \\texttt{no-context} chiếm tỷ lệ cao nhất ở cả hai tập: nguyên nhân "
        "nằm ngay trong chính câu mang cảm xúc.",
    ))


def _gom_moc(phan: pd.DataFrame, cot: str,
             moc: list[tuple[str, int, int]]) -> list[tuple[str, int, float]]:
    tong = phan["count"].sum()
    ket_qua = []
    for nhan, lo, hi in moc:
        m = (phan[cot] >= lo) & (phan[cot] <= hi)
        c = int(phan.loc[m, "count"].sum())
        ket_qua.append((nhan, c, c / tong))
    return ket_qua


def bang_khoang_cach() -> None:
    df = doc("distance.csv")
    moc = [("0 (chính câu đó)", 0, 0), ("1 câu", 1, 1), ("2 câu", 2, 2),
           ("3 câu", 3, 3), ("4--9 câu", 4, 9), ("$\\geq$ 10 câu", 10, 10 ** 6)]
    gom, xa_nhat, am = {}, {}, {}
    for bo, phan in df.groupby("dataset"):
        gom[bo] = _gom_moc(phan, "distance", moc)
        xa_nhat[bo] = int(phan["distance"].max())
        am[bo] = int(phan.loc[phan["distance"] < 0, "count"].sum())
    dong = []
    for i, (nhan, _, _) in enumerate(gom["dailydialog"]):
        o = [nhan]
        for bo in ("dailydialog", "iemocap"):
            _, c, r = gom[bo][i]
            o += [so(c), phan_tram(r)]
        dong.append(" & ".join(o))
    dong.append("\\midrule")
    dong.append(" & ".join([
        "Xa nhất",
        f"\\multicolumn{{2}}{{c}}{{{xa_nhat['dailydialog']} câu}}",
        f"\\multicolumn{{2}}{{c}}{{{xa_nhat['iemocap']} câu}}",
    ]))
    ghi("tab_distance.tex", bang(
        "lrrrr",
        "Khoảng cách từ câu mang cảm xúc đến câu nguyên nhân.",
        "tab:distance",
        "Khoảng cách & \\multicolumn{2}{c}{RECCON-DD} & "
        "\\multicolumn{2}{c}{RECCON-IE} \\\\\n    & Số & \\% & Số & \\%",
        dong,
        f"RECCON-DD còn {am['dailydialog']} trường hợp khoảng cách âm (nguyên nhân "
        "được gán ở câu \\textit{sau} câu mang cảm xúc) --- đây là bất nhất của bản "
        "gán nhãn, được nêu ở mục hạn chế dữ liệu.",
    ))


def bang_so_nguyen_nhan() -> None:
    df = doc("n_causes.csv")
    moc = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("$\\geq$ 4", 4, 10 ** 6)]
    gom, tb = {}, {}
    for bo, phan in df.groupby("dataset"):
        gom[bo] = _gom_moc(phan, "n_causes", moc)
        tb[bo] = (phan["n_causes"] * phan["count"]).sum() / phan["count"].sum()
    dong = []
    for i, (nhan, _, _) in enumerate(gom["dailydialog"]):
        o = [nhan]
        for bo in ("dailydialog", "iemocap"):
            _, c, r = gom[bo][i]
            o += [so(c), phan_tram(r)]
        dong.append(" & ".join(o))
    dong.append("\\midrule")
    dong.append(" & ".join([
        "Trung bình",
        "\\multicolumn{2}{c}{" + f"{tb['dailydialog']:.2f}".replace(".", ",") + "}",
        "\\multicolumn{2}{c}{" + f"{tb['iemocap']:.2f}".replace(".", ",") + "}",
    ]))
    ghi("tab_n_causes.tex", bang(
        "lrrrr",
        "Số nguyên nhân trên mỗi câu mang cảm xúc.",
        "tab:n-causes",
        "Số ng.nhân & \\multicolumn{2}{c}{RECCON-DD} & "
        "\\multicolumn{2}{c}{RECCON-IE} \\\\\n    & Số câu & \\% & Số câu & \\%",
        dong,
        "Tỷ lệ câu có $\\geq 2$ nguyên nhân là lý do bài toán được đặt thành phân "
        "loại nhị phân độc lập trên từng cặp, không phải chọn một ứng viên duy nhất.",
    ))


def bang_quan_he_nguoi_noi() -> None:
    df = doc("speaker_relation.csv")
    nhan_moi = {
        "chinh no (self-loop)": "Chính câu đó (\\textit{self})",
        "cung nguoi noi (intra)": "Cùng người nói (\\textit{intra})",
        "khac nguoi noi (inter)": "Khác người nói (\\textit{inter})",
    }
    tra = {bo: phan.set_index("relation") for bo, phan in df.groupby("dataset")}
    dong = []
    for goc, moi in nhan_moi.items():
        o = [moi]
        for bo in ("dailydialog", "iemocap"):
            r = tra[bo].loc[goc]
            o += [so(r["count"]), phan_tram(r["ratio"])]
        dong.append(" & ".join(o))
    ghi("tab_speaker_relation.tex", bang(
        "lrrrr",
        "Quan hệ người nói giữa câu mang cảm xúc và câu nguyên nhân.",
        "tab:speaker-relation",
        "Quan hệ & \\multicolumn{2}{c}{RECCON-DD} & "
        "\\multicolumn{2}{c}{RECCON-IE} \\\\\n    & Số & \\% & Số & \\%",
        dong,
        "Ba hàng này tương ứng đúng ba loại cạnh của đồ thị hội thoại được thiết kế "
        "ở Chương~\\ref{ch:thiet-ke}.",
    ))


def bang_do_dai() -> None:
    df = doc("length.csv")
    muc = ["p50", "p75", "p90", "p95", "p99", "p100"]
    dong = []
    for chi_so, ten in (("words_per_utt", "Số từ / câu"),
                        ("turns_per_dialogue", "Số lượt / hội thoại")):
        dong.append(f"\\multicolumn{{{len(muc) + 1}}}{{l}}{{\\textit{{{ten}}}}}")
        for bo in ("dailydialog", "iemocap"):
            phan = df[(df["dataset"] == bo) & (df["metric"] == chi_so)]
            tra = phan.set_index("percentile")["value"]
            dong.append(" & ".join([f"\\quad {TEN_BO[bo]}"] + [so(tra[p]) for p in muc]))
    ghi("tab_length.tex", bang(
        "l" + "r" * len(muc),
        "Phân vị độ dài câu và độ dài hội thoại.",
        "tab:length",
        "Tập & " + " & ".join(p.upper() for p in muc),
        dong,
        "Phân vị 99 của số từ/câu trên RECCON-DD là căn cứ chọn "
        "\\texttt{max\\_length}. Hội thoại RECCON-IE dài gấp nhiều lần RECCON-DD, "
        "dẫn đến đồ thị lớn hơn đáng kể.",
    ))


def bang_mat_can_bang() -> None:
    df = doc("quality.csv")
    dong = []
    for _, r in df.iterrows():
        dong.append(" & ".join([
            f"{TEN_BO[r['dataset']]} / {r['split']}",
            so(r["n_pairs"]),
            so(r["n_pos"]),
            so(r["n_neg"]),
            f"{r['pos_weight']:.2f}".replace(".", ","),
        ]))
    ghi("tab_quality.tex", bang(
        "lrrrr",
        "Mất cân bằng nhãn trên các cặp (target, candidate) sau khi loại trùng lặp.",
        "tab:quality",
        "Tập & Số cặp & Nhãn dương & Nhãn âm & Tỷ lệ âm/dương",
        dong,
        "Tỷ lệ âm/dương của tập huấn luyện được dùng làm \\texttt{pos\\_weight} "
        "trong \\texttt{BCEWithLogitsLoss}. Độ mất cân bằng này cũng là lý do báo "
        "cáo Pos.F1 / Neg.F1 / macro F1 thay vì accuracy.",
    ))


# ---------------------------------------------------------------- hình

HINH = [
    "fig_emotion_dist.pdf",
    "fig_cause_types.pdf",
    "fig_distance.pdf",
    "fig_n_causes.pdf",
    "fig_speaker_relation.pdf",
    "fig_imbalance.pdf",
    "fig_length.pdf",
]


def copy_hinh() -> None:
    TEX_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ten in HINH:
        nguon = FIGURES_DIR / ten
        if not nguon.is_file():
            print(f"  [thiếu] {ten} -- chạy 'python -m src.eda.figures' trước")
            continue
        shutil.copy2(nguon, TEX_FIGURES_DIR / ten)
        print(f"  report/figures/{ten}")


# ---------------------------------------------------------------- main

def main() -> None:
    TEX_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("Sinh bảng LaTeX:")
    bang_quy_mo()
    bang_cam_xuc()
    bang_loai_nguyen_nhan()
    bang_khoang_cach()
    bang_so_nguyen_nhan()
    bang_quan_he_nguoi_noi()
    bang_do_dai()
    bang_mat_can_bang()
    print("Copy hình:")
    copy_hinh()
    print("\nXong. Bây giờ biên dịch report/main.tex.")


if __name__ == "__main__":
    main()
