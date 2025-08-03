import torch
import random
import re
import matplotlib.pyplot as plt
class EmbeddingMatrix(torch.nn.Module):
    def __init__(self,vocab_size,d):
        super().__init__()
        self.Embedding=torch.nn.Parameter(torch.rand(d,vocab_size),requires_grad=True)
    def forward(self,x):
        return self.Embedding[:,x]
class Cbow(torch.nn.Module):
    def __init__(self,vocab_size,d):
        super().__init__()
        self.Embedding = EmbeddingMatrix(vocab_size,d)
    def forward(self,x):
        return self.Embedding(x).mean(-1)
def get_dictionary(corpus,vocab={},freq={}):
    i=len(vocab)
    for word in corpus:
        if word not in vocab:
            vocab[word]=i
            i+=1
        if word in freq:
            freq[word]+=1
        else:
            freq[word]=1
    inverse_vocab={i:word for word,i in vocab.items()}
    return vocab,freq,inverse_vocab
def get_sample(vocab,freq,k):
    weightage=list(map(lambda f:f**0.75,freq.values()))
    sample=random.choices(list(map(lambda a:vocab[a],freq.keys())),weightage,k=k)
    return sample
def get_corpus(PATH):
    with open(PATH) as f:
        text=f.read()
    text=text.lower()
    text=re.sub(r'\.','\n',text)
    text=re.sub(r'-',' ',text)
    text=re.sub(r'[!@#$%^&*?,\(\)\{\}<>/:;\'|\\\\[\]"]','',text)
    text=re.sub(r'[0-9]','',text)
    text=text.split('\n')
    text=list(map(lambda a:a.split(),text))
    text=list([line for line in text if len(line)>0])
    return text
def get_train_data(PATH,k=2):
    corpus=get_corpus(PATH)
    text=[]
    for line in corpus:
        text.extend(line)
    vocab,freq,inverse_vocab = get_dictionary(text)
    train_data=[]
    for line in corpus:
        for i in range(len(line)):
            context=line[max(0,i-k):i]+line[i+1:min(len(line),i+k+1)]
            if len(context)<2:
                continue
            context=torch.tensor(list(map(lambda a:vocab[a],context)))
            centre_word=line[i:i+1]
            centre_word=torch.tensor(list(map(lambda a:vocab[a],centre_word)))
            negative_sample=torch.tensor(get_sample(vocab,freq,2*k+1))
            train_data.append([])
            for j in range(len(context)):
                target=torch.zeros(context[j:j+1].shape[0])
                target[0]=1
                train_data[-1].append((context[j:j+1],torch.hstack((centre_word,negative_sample)),target))
    return train_data,vocab
def BCELoss(yhat,y):
    loss=-(y*torch.log(yhat)+(1-y)*torch.log(1-yhat))
    return loss.mean()
if __name__=="__main__":
    PATH='/Users/shivangikhushara/Downloads/leetcode.txt'
    train_data,vocab=get_train_data(PATH)
    vocab_size=len(vocab)
    model=Cbow(vocab_size,10)
    lr=0.0001
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    epoches=100
    for epoch in range(epoches):
        for line in train_data:
            loss=0
            for centre,context,target in line:
                centre_est=model(context).view(1,-1)@model(centre).view(-1,1)
                centre_est=torch.nn.Sigmoid()(centre_est)
                # print(centre_est,context)
                loss+=BCELoss(centre_est,context)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'epoch: {epoch}/{epoches} train_loss: {loss}')