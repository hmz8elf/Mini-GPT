from dataclasses import dataclass
import torch
from dataset import load_data, train_val_split, get_batch
from model import BigramModel


@dataclass
class Config:
    data_path: str = "./data/input.txt"
    batch_size: int = 32
    block_size: int = 8
    max_steps: int = 5000
    lr: float = 1e-2
    eval_interval: int = 500
    eval_iters: int = 200
    seed: int = 1337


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
    return history


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, data = load_data(cfg.data_path)
    train_data, val_data = train_val_split(data)

    model = BigramModel(tokenizer.vocab_size).to(device)
    train(model, train_data, val_data, cfg, device)

    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(tokenizer.decode(model.generate(start, 300)[0].tolist()))


if __name__ == "__main__":
    main()