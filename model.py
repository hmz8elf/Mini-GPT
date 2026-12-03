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
    def __init__(self, n_embd, head_size , block_size, dropout=0.0) :
        super().__init__()
        self.key = nn.Linear(n_embd,head_size, bias=False)
        self.query = nn.Linear(n_embd,head_size, bias=False)
        self.value = nn.Linear(n_embd,head_size, bias=False)
        tril= torch.tril(torch.ones((block_size , block_size)))
        self.head_size = head_size
        self.register_buffer("tril",tril )
        self.dropout = nn.Dropout(dropout)

    def forward(self, X) :
        _, T, _ = X.shape
        K = self.key(X)
        Q = self.query(X)
        V = self.value( X)
        S = (Q @ K.transpose(-2,-1)) / m.sqrt(self.head_size)
        S = S.masked_fill(self.tril[:T, :T] == 0 , float("-inf"))
        A = F.softmax(S, dim=-1)
        A = self.dropout(A)
        return A @ V

class MultiHeadAttention (nn.Module) :
    def __init__(self, n_embd, n_head,block_size, dropout=0.0) :
        super().__init__()
        assert n_embd % n_head == 0, "n_embd doit être divisible par n_head"
        self.heads = nn.ModuleList( [Head(n_embd,n_embd // n_head,block_size,dropout) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd,n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self,X) :
        Y = [ head(X) for head in self.heads ]
        Y = torch.cat(Y, dim =-1)
        return self.dropout(self.proj(Y))


class FeedForward(nn.Module) :
    def __init__(self, n_embd, dropout=0.0) :
        super().__init__()
        self.sequentiel = nn.Sequential(
            nn.Linear(n_embd,4* n_embd), nn.ReLU(),
            nn.Linear(4*n_embd,n_embd),
            nn.Dropout(dropout))
    
    def forward(self, X) :
        return self.sequentiel(X)


class Block(nn.Module) :
    def __init__(self,n_embd, n_head, block_size, dropout=0.0) :
        super().__init__()
        self.mha = MultiHeadAttention(n_embd,n_head,block_size,dropout)
        self.feedForward = FeedForward(n_embd,dropout)
        self.layerNorm1 = nn.LayerNorm(n_embd)
        self.layerNorm2 = nn.LayerNorm(n_embd)

    def forward(self,X) :
        X = (X + self.mha(self.layerNorm1(X)))
        return (X + self.feedForward(self.layerNorm2(X)))
    

class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()                                                  
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout)
                                      for _ in range(n_layer)])                
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)                         
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)                                   
        pos = self.pos_emb(torch.arange(T, device=idx.device))  
        x = x + pos                                             
        x = self.blocks(x)                                      
        x = self.ln_f(x)                                        
        logits = self.lm_head(x)                                
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]                
            logits, _ = self(idx_cond)                           
            logits = logits[:, -1, :]                           
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, 1)        
            idx = torch.cat((idx, idx_next), dim=1)        
        return idx