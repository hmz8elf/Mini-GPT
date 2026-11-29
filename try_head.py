import torch 
from model import Head


torch.manual_seed(123456789)
X = torch.randn(4,8,32)
head = Head(n_embd=32, head_size=16,block_size=8)
out = head(X)
print(out.shape)
