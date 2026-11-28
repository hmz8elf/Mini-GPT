
class CharTokenizer :
    def __init__(self,text : str) :
        self.vocab = sorted(set(text))
        self.vocab_size = len(self.vocab)
        self.stoi ={}
        self.itos = {}
        for i,v in enumerate(self.vocab) :
            self.stoi[v] = i
            self.itos[i] = v

    def __repr__(self):
        return "Vocab : "+str(self.vocab)
    
    def encode(self, text : str) :
        inds = [self.stoi[v] for v in text]
        return inds
        
    def decode (self, Indx : list) :
        text = [self.itos[i] for i in Indx]
        return "".join(text)
    
if __name__ == "__main__" : 
    with open("./data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    V = CharTokenizer(text)
    print(V)
    test = V.decode(V.encode("hamza")) == "hamza"
    print(test)