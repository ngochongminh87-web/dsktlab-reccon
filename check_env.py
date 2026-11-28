import torch, torch_geometric, transformers, sklearn, pandas, matplotlib
print("python      ", __import__("sys").version.split()[0])
print("torch       ", torch.__version__)
print("torch_geom  ", torch_geometric.__version__)
print("transformers", transformers.__version__)

# Thử lớp GNN — nếu chạy, PyG đã OK
from torch_geometric.nn import RGCNConv
x  = torch.randn(5, 16)
ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
et = torch.tensor([0, 1, 0, 1])
print("RGCN out    ", RGCNConv(16, 8, 2)(x, ei, et).shape)   # kỳ vọng [5, 8]

# Thử tải encoder (lần đầu tải ~500MB, có cache cho lần sau)
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("roberta-base")
enc = AutoModel.from_pretrained("roberta-base")
print("encoder     ", f"{sum(p.numel() for p in enc.parameters())/1e6:.1f}M params")
print("\n>>> MOI THU DA SAN SANG")