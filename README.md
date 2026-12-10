# dsktlab-reccon

Bài entrance test KTLab (Group 3) — hướng 3: Xử lý ngôn ngữ tự nhiên dựa trên đồ thị, trên bộ dữ liệu **RECCON** (Recognizing Emotion Cause in Conversations).

Repo gồm hai phần việc:

- **Task 1** — Khám phá và phân tích dữ liệu (EDA).
- **Task 2** — Khảo sát phương pháp và chạy thực nghiệm trên subtask *Causal Emotion Entailment*.

## Cấu trúc thư mục

```
Directory structure:
└── ngochongminh87-web-dsktlab-reccon/
    ├── README.md
    ├── check_env.py
    ├── check_label_emotion.py
    ├── pytest.ini
    ├── requirements-lock.txt
    ├── requirements.txt
    ├── data/
    │   └── raw/
    │       └── RECCON/
    │           ├── README.md
    │           ├── eval_classification.py
    │           ├── eval_qa.py
    │           ├── evaluate_squad.py
    │           ├── requirements.txt
    │           ├── train_classification.py
    │           ├── train_qa.py
    │           ├── outputs/
    │           │   └── README.md
    │           ├── results/
    │           │   └── README.md
    │           └── simpletransformers/
    │               ├── __init__.py
    │               ├── model.py
    │               ├── classification/
    │               │   ├── __init__.py
    │               │   ├── classification_utils.py
    │               │   ├── multi_label_classification_model.py
    │               │   └── transformer_models/
    │               │       ├── __init__.py
    │               │       ├── albert_model.py
    │               │       ├── bert_model.py
    │               │       ├── camembert_model.py
    │               │       ├── distilbert_model.py
    │               │       ├── electra_model.py
    │               │       ├── flaubert_model.py
    │               │       ├── layoutlm_model.py
    │               │       ├── mmbt_model.py
    │               │       ├── roberta_model.py
    │               │       ├── xlm_model.py
    │               │       ├── xlm_roberta_model.py
    │               │       └── xlnet_model.py
    │               ├── config/
    │               │   ├── __init__.py
    │               │   ├── global_args.py
    │               │   ├── model_args.py
    │               │   └── utils.py
    │               ├── conv_ai/
    │               │   ├── __init__.py
    │               │   ├── conv_ai_model.py
    │               │   └── conv_ai_utils.py
    │               ├── custom_models/
    │               │   ├── __init__.py
    │               │   └── models.py
    │               ├── experimental/
    │               │   ├── __init__.py
    │               │   └── classification/
    │               │       ├── __init__.py
    │               │       ├── classification_model.py
    │               │       ├── classification_utils.py
    │               │       ├── multi_label_classification_model.py
    │               │       └── transformer_models/
    │               │           ├── __init__.py
    │               │           ├── albert_model.py
    │               │           ├── bert_model.py
    │               │           ├── camembert_model.py
    │               │           ├── distilbert_model.py
    │               │           ├── roberta_model.py
    │               │           ├── xlm_model.py
    │               │           └── xlnet_model.py
    │               ├── language_generation/
    │               │   ├── __init__.py
    │               │   ├── language_generation_model.py
    │               │   └── language_generation_utils.py
    │               ├── language_modeling/
    │               │   ├── __init__.py
    │               │   └── language_modeling_utils.py
    │               ├── language_representation/
    │               │   ├── __init__.py
    │               │   ├── representation_model.py
    │               │   └── transformer_models/
    │               │       ├── __init__.py
    │               │       ├── bert_model.py
    │               │       └── gpt2_model.py
    │               ├── ner/
    │               │   ├── __init__.py
    │               │   └── ner_utils.py
    │               ├── question_answering/
    │               │   ├── __init__.py
    │               │   └── question_answering_model.py
    │               ├── seq2seq/
    │               │   ├── __init__.py
    │               │   └── seq2seq_utils.py
    │               ├── streamlit/
    │               │   ├── __init__.py
    │               │   ├── classification_view.py
    │               │   ├── ner_view.py
    │               │   ├── qa_view.py
    │               │   ├── simple_view.py
    │               │   └── streamlit_utils.py
    │               └── t5/
    │                   ├── __init__.py
    │                   ├── run_simple_transformers_streamlit_app.py
    │                   ├── t5_model.py
    │                   └── t5_utils.py
    ├── experiments/
    │   └── runs/
    │       └── heuristic/
    │           ├── metrics.json
    │           └── predictions_dailydialog_valid.csv
    ├── notebooks/
    │   └── 99_kaggle_train.ipynb
    ├── report/
    │   └── README.md
    ├── results/
    │   └── tables/
    │       ├── cause_types.csv
    │       ├── distance.csv
    │       ├── labels.csv
    │       ├── length.csv
    │       ├── n_causes.csv
    │       ├── quality.csv
    │       ├── scale.csv
    │       └── speaker_relation.csv
    ├── src/
    │   ├── __init__.py
    │   ├── data/
    │   │   ├── __init__.py
    │   │   ├── build_graph.py
    │   │   ├── build_pairs.py
    │   │   ├── check_pairs.py
    │   │   ├── load_annotation.py
    │   │   ├── load_subtask2.py
    │   │   ├── normalize.py
    │   │   └── paths.py
    │   ├── eda/
    │   │   ├── __init__.py
    │   │   ├── figures.py
    │   │   ├── show_one_dialogue.py
    │   │   ├── stats.py
    │   │   ├── stats_labels.py
    │   │   ├── stats_length.py
    │   │   ├── stats_quality.py
    │   │   ├── stats_scale.py
    │   │   └── stats_speaker.py
    │   ├── evaluation/
    │   │   ├── __init__.py
    │   │   ├── aggregate.py
    │   │   ├── baseline_heuristic.py
    │   │   ├── error_analysis.py
    │   │   └── metrics.py
    │   ├── models/
    │   │   ├── __init__.py
    │   │   ├── baseline_flat.py
    │   │   ├── cee_model.py
    │   │   ├── encoder.py
    │   │   ├── graph.py
    │   │   └── pair_head.py
    │   ├── report/
    │   │   └── __init__.py
    │   └── training/
    │       ├── __init__.py
    │       ├── collate.py
    │       ├── dataset.py
    │       ├── seed.py
    │       └── train.py
    └── tests/
        └── test_graph.py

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
