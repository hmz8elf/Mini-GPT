from tokenizer import CharTokenizer
import random
import string
import pytest

ALPHABET = string.ascii_letters + string.digits + " \n.,;:!?'-"

def random_text(n, seed):
    rng = random.Random(seed)
    return "".join(rng.choices(ALPHABET, k=n))

def test_encode_decode_reversible():
    text = "dhovgZYHFOFGUPHRGFUYUUAEDHjfgyzpiCHJDUIEPFHZJOGHjdhfhhgqfhuIFIJKOOVHUUZRFUBHJHGYUJdfrrhurtgioepekdhcbnbxywhwhgqskjdkformeldofiugyhr"
    tok = CharTokenizer(text)
    assert tok.decode(tok.encode(text)) == text

def test_vocab_size():
    tok = CharTokenizer("hello world")
    assert tok.vocab_size == 8

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_encode_decode_reversible(seed):
    text = random_text(500, seed)
    tok = CharTokenizer(text)
    assert tok.decode(tok.encode(text)) == text

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_indices_range(seed):
    text = random_text(500, seed)
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    assert all(0 <= i < tok.vocab_size for i in ids)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vocab_sorted(seed):
    tok = CharTokenizer(random_text(500, seed))
    assert tok.vocab == sorted(tok.vocab)

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unknown_char_raises(seed):
    tok = CharTokenizer(random_text(500, seed))
    with pytest.raises(KeyError):
        tok.encode("<")