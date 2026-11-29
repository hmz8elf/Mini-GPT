import torch 
from model import GPT

torch.manual_seed(123456789)
B, T, vocab_size = 4, 8, 65
model = GPT(vocab_size, n_embd=32, n_head=4, n_layer=2, block_size=T)

idx = torch.randint(0, vocab_size, (B, T))
targets = torch.randint(0, vocab_size, (B, T))
logits, loss = model(idx, targets)

print(logits.shape)
print(loss.item())

out = model.generate(torch.zeros((1, 1), dtype=torch.long), 20)
print(out.shape)