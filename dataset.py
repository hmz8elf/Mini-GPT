import torch 
from tokenizer import CharTokenizer


def load_data (path : str) :
    with open(path,"r", encoding="utf-8") as f :
        text = f.read()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text),dtype=torch.long)
    return tokenizer , data

def train_val_split(data , prop = 0.9) :
    n = int ( prop * len(data))
    train_data = data[:n]
    test_data = data[n:]
    return train_data , test_data

def get_batch(data,B,T,device) :
    idx = torch.randint(0,len(data)-T, (B,))
    X = torch.stack([data[i:i+T] for i in idx])
    Y = torch.stack([data[i+1:i+T+1] for i in idx])
    return X.to(device), Y.to(device)

if __name__ == "__main__" :
    data1 = torch.arange(20)
    B=2
    T=4
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    X,Y = get_batch(data1,B,T,device)
    print("X : ",X)
    print("Y : ",Y)

    print("V2 :")
    B=4
    T=8
    _,data = load_data("./data/input.txt")
    train_data , val_data = train_val_split(data,0.8)
    X,Y = get_batch(train_data,B,T,device)
    print("X : ",X)
    print("Y : ",Y)