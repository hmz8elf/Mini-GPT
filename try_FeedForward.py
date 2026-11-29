import torch 
from model import FeedForward


torch.manual_seed(1447852369)
X = torch.randn((4,8,32))
model = FeedForward(32)
Y = model(X)
print(Y.shape)