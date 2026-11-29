import torch 
from model import MultiHeadAttention

torch.manual_seed(147852369)
X = torch.randn((4,8,32))
B, T, n_embd, n_head = 4, 8, 32, 4

model = MultiHeadAttention(n_embd,n_head,T)
y = model(X)
print(y.shape)