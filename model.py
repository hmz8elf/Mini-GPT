import torch 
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
