import torch 
from model import Block

torch.manual_seed(147852369)
X = torch.randn((4,8,32))
n_head = 4
block_size = 8

model = Block(32,n_head,block_size)
Y = model(X)
print(Y.shape)