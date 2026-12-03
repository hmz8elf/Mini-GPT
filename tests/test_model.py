import math

import pytest
import torch

from model import GPT, Block, Head, MultiHeadAttention

# Petites tailles pour que les tests tournent vite sur CPU
VOCAB_SIZE = 65
N_EMBD = 32
N_HEAD = 4
N_LAYER = 2
BLOCK_SIZE = 16
B, T = 2, 8  # T < BLOCK_SIZE pour tester aussi le masque tronqué
DEVICE = "cpu"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_head_shape():
    head_size = N_EMBD // N_HEAD
    head = Head(N_EMBD, head_size, BLOCK_SIZE, dropout=0.1).to(DEVICE)
    x = torch.randn(B, T, N_EMBD, device=DEVICE)
    assert head(x).shape == (B, T, head_size)


def test_multihead_shape():
    mha = MultiHeadAttention(N_EMBD, N_HEAD, BLOCK_SIZE, dropout=0.1).to(DEVICE)
    x = torch.randn(B, T, N_EMBD, device=DEVICE)
    assert mha(x).shape == (B, T, N_EMBD)


def test_block_shape():
    block = Block(N_EMBD, N_HEAD, BLOCK_SIZE, dropout=0.1).to(DEVICE)
    x = torch.randn(B, T, N_EMBD, device=DEVICE)
    assert block(x).shape == (B, T, N_EMBD)


def test_gpt_shapes():
    model = GPT(VOCAB_SIZE, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE, dropout=0.1).to(DEVICE)
    idx = torch.randint(0, VOCAB_SIZE, (B, T), device=DEVICE)

    logits, loss = model(idx)
    assert logits.shape == (B, T, VOCAB_SIZE)
    assert loss is None

    logits, loss = model(idx, idx)
    assert logits.shape == (B, T, VOCAB_SIZE)
    assert loss.shape == ()


def test_gpt_generate_shape():
    model = GPT(VOCAB_SIZE, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE).to(DEVICE)
    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    # Plus de tokens que block_size pour vérifier le recadrage du contexte
    out = model.generate(start, max_new_tokens=BLOCK_SIZE + 4)
    assert out.shape == (1, 1 + BLOCK_SIZE + 4)


def test_initial_loss_close_to_ln_vocab():
    # À l'initialisation, la prédiction est quasi uniforme : perte ~ ln(vocab_size)
    model = GPT(VOCAB_SIZE, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE).to(DEVICE)
    model.eval()
    X = torch.randint(0, VOCAB_SIZE, (32, BLOCK_SIZE), device=DEVICE)
    Y = torch.randint(0, VOCAB_SIZE, (32, BLOCK_SIZE), device=DEVICE)
    with torch.no_grad():
        _, loss = model(X, Y)
    expected = math.log(VOCAB_SIZE)
    assert abs(loss.item() - expected) < 0.5, f"loss={loss.item():.3f}, ln(V)={expected:.3f}"
