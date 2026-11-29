import torch 
import math as m
from torch import nn
import torch.nn.functional as F

class BigramModel(nn.Module) :
    def __init__(self,vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size,vocab_size)

    def forward(self, idx , targets= None) :
        logits = self.table(idx)
        if (targets is None) :
            return logits, None
        B,T,C = logits.shape
        loss = F.cross_entropy(logits.view(B*T,C), targets.view(B*T) )
        return logits, loss

    @torch.no_grad()
    def generate(self,idx,max_new_tokens ) :
        for _ in range(max_new_tokens) :
            logits, _ = self(idx)
            logits = logits[:, -1, :]
            proba = F.softmax(logits,dim=-1)
            idx_next = torch.multinomial(proba, 1) 
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

class Head (nn.Module) :
    def __init__(self, n_embd, head_size , block_size) :
        super().__init__()
        self.key = nn.Linear(n_embd,head_size, bias=False)
        self.query = nn.Linear(n_embd,head_size, bias=False)
        self.value = nn.Linear(n_embd,head_size, bias=False)
        tril= torch.tril(torch.ones((block_size , block_size)))
        self.head_size = head_size
        self.register_buffer("tril",tril )

    def forward(self, X) :
        _, T, _ = X.shape
        K = self.key(X)
        Q = self.query(X)
        V = self.value( X)
        S = (Q @ K.transpose(-2,-1)) / m.sqrt(self.head_size)
        S = S.masked_fill(self.tril[:T, :T] == 0 , float("-inf"))
        A = F.softmax(S, dim=-1)
        return A @ V

class MultiHeadAttention (nn.Module) :
    def __init__(self, n_embd, n_head,block_size) :
        super().__init__()
        assert n_embd % n_head == 0, "n_embd doit être divisible par n_head"
        self.heads = nn.ModuleList( [Head(n_embd,n_embd // n_head,block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd,n_embd)

    def forward(self,X) :
        Y = [ head(X) for head in self.heads ]
        Y = torch.cat(Y, dim =-1)
        return self.proj(Y)


class FeedForward(nn.Module) :
    def __init__(self, n_embd) :
        super().__init__()
        self.sequentiel = nn.Sequential(
            nn.Linear(n_embd,4* n_embd), nn.ReLu(),
            nn.Linear(4*n_embd,n_embd))
    
    def forward(self, X) :
        return self.sequentiel(X)


