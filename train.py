from dataclasses import dataclass
import csv
import os
import torch
from dataset import load_data, train_val_split, get_batch
from model import BigramModel, GPT


@dataclass
class Config:
    data_path: str = "./data/input.txt"
    batch_size: int = 64
    block_size: int = 256
    max_steps: int = 5000
    lr: float = 3e-4
    eval_interval: int = 500
    eval_iters: int = 200
    seed: int = 1337
    n_embd : int = 384
    n_head : int = 6
    n_layer : int = 6
    dropout: float = 0.2


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg: Config, device):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            X, Y = get_batch(data, cfg.batch_size, cfg.block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(model, train_data, val_data, cfg, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    history = []
    for step in range(cfg.max_steps):
        if step % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            history.append((step, losses["train"], losses["val"]))
            print(f"step : {step} : train {losses['train']:.4f} | val {losses['val']:.4f}")
        X, Y = get_batch(train_data, cfg.batch_size, cfg.block_size, device)
        _, loss = model(X, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    losses = estimate_loss(model, train_data, val_data, cfg, device)
    history.append((cfg.max_steps, losses["train"], losses["val"]))
    print(f"step : {cfg.max_steps} : train {losses['train']:.4f} | val {losses['val']:.4f}")
    return history


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, data = load_data(cfg.data_path)
    train_data, val_data = train_val_split(data)

    model = GPT(tokenizer.vocab_size,cfg.n_embd,cfg.n_head,cfg.n_layer,cfg.block_size,cfg.dropout).to(device)
    nbr_param = sum(p.numel() for p in model.parameters())
    print("Nombre des parametres : ",nbr_param)

    history = train(model, train_data, val_data, cfg, device)

    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerows(history)
    torch.save(model.state_dict(), "checkpoints/gpt.pt")

    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample = tokenizer.decode(model.generate(start, 500)[0].tolist())
    print(sample)

    os.makedirs("samples", exist_ok=True)
    with open("samples/sample.txt", "w", encoding="utf-8") as f:
        f.write(sample)

    if device == "cuda":
        print(f"Mémoire GPU max : {torch.cuda.max_memory_allocated() / 1024**3:.2f} Go")

if __name__ == "__main__":
    main()