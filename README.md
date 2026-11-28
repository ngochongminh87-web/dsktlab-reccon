# dsktlab-reccon

Bài entrance test KTLab (Group 3) — hướng 3: Xử lý ngôn ngữ tự nhiên dựa trên đồ thị, trên bộ dữ liệu **RECCON** (Recognizing Emotion Cause in Conversations).

Repo gồm hai phần việc:

- **Task 1** — Khám phá và phân tích dữ liệu (EDA).
- **Task 2** — Khảo sát phương pháp và chạy thực nghiệm trên subtask *Causal Emotion Entailment*.

## Cấu trúc thư mục

```
dsktlab-reccon/
├── data/
│   └── raw/RECCON/        # bản sao repo declare-lab/RECCON (xem "Chuẩn bị dữ liệu")
├── notebooks/             # notebook EDA và phân tích lỗi
├── src/                   # code dùng lại được: loaders, model, train, evaluate
├── configs/               # cấu hình từng thực nghiệm (YAML)
├── experiments/runs/      # output mỗi lần chạy: config, metrics, predictions
├── results/               # hình (.pdf) và bảng (.tex) dùng cho báo cáo
├── report/                # nguồn LaTeX của báo cáo
├── requirements.txt
└── check_env.py           # kiểm tra môi trường đã cài đúng chưa
```

## Cài đặt môi trường

Yêu cầu: Python 3.11 trở lên (đã kiểm thử trên 3.13.9), Git.

```bash
git clone https://github.com/ngochongminh87-web/dsktlab-reccon.git
cd dsktlab-reccon

python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash)
# source .venv/bin/activate       # Linux / macOS

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Kiểm tra môi trường:

```bash
python check_env.py
```

Lệnh này in phiên bản `torch`, `torch_geometric`, `transformers`, chạy thử một lớp `RGCNConv`
và tải `roberta-base`. Chạy sạch nghĩa là môi trường đã sẵn sàng.

> Bản PyTorch CPU là đủ: phần nặng được chạy trên Kaggle, còn máy cá nhân chỉ dùng để
> viết code và chạy EDA.

## Chuẩn bị dữ liệu

Thư mục `data/raw/RECCON/` trong repo này **chỉ chứa phần nhẹ**: tài liệu, mã nguồn gốc
và `data/original_annotation/` (5,3 MB).

Hai thư mục dữ liệu đã tiền xử lý **không được đưa vào Git** vì tổng dung lượng 476 MB:

| Thư mục | Dung lượng | Nội dung |
|---|---|---|
| `data/raw/RECCON/data/subtask1/` | 304 MB | Causal Span Extraction, định dạng QA kiểu SQuAD, 3 fold |
| `data/raw/RECCON/data/subtask2/` | 172 MB | Causal Emotion Entailment, định dạng CSV, 3 fold |

Dữ liệu này là bản công khai của nhóm tác giả gốc. Lấy về như sau:

```bash
# Clone repo gốc vào một thư mục tạm
git clone https://github.com/declare-lab/RECCON.git /tmp/RECCON_src

# Chép hai thư mục dữ liệu vào đúng chỗ
cp -r /tmp/RECCON_src/data/subtask1 data/raw/RECCON/data/
cp -r /tmp/RECCON_src/data/subtask2 data/raw/RECCON/data/

rm -rf /tmp/RECCON_src
```

Kiểm tra đã lấy đủ:

```bash
find data/raw/RECCON/data/subtask1 data/raw/RECCON/data/subtask2 -type f | wc -l   # kỳ vọng 48
du -sh data/raw/RECCON/data/subtask1 data/raw/RECCON/data/subtask2
```

> **Lưu ý khi dùng dữ liệu.** Nhãn cảm xúc trong các file JSON gốc chưa được chuẩn hoá:
> tồn tại song song `happiness` / `happy` / `happines`, `sadness` / `sad`,
> `anger` / `angry`, `surprise` / `surprised`. Bảng thống kê trong bài báo gốc đã gộp
> chúng lại. Phải chuẩn hoá nhãn trước khi thống kê, nếu không số liệu sẽ lệch so với
> bài báo.

## Nguồn

- Poria et al. (2021). *Recognizing Emotion Cause in Conversations*. Cognitive Computation.
  Bản preprint: [arXiv:2012.11820](https://arxiv.org/abs/2012.11820)
- Mã nguồn và dữ liệu gốc: [declare-lab/RECCON](https://github.com/declare-lab/RECCON)

## Trạng thái

Dự án đang trong quá trình thực hiện. Phần hướng dẫn chạy từng thực nghiệm sẽ được bổ
sung vào mục riêng khi pipeline hoàn thiện.
