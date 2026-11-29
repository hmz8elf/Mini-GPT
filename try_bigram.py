import torch
from dataset import load_data, train_val_split, get_batch
from model import BigramModel

device = "cuda" if torch.cuda.is_available() else "cpu"

tok, data = load_data("./data/input.txt")
train_data, val_data = train_val_split(data)

model = BigramModel(tok.vocab_size).to(device)
X, Y = get_batch(train_data, 4, 8, device)

logits, loss = model(X, Y)
print("logits :", logits.shape)
print("loss :", loss.item())

start = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(start, 100)
print(tok.decode(out[0].tolist()))