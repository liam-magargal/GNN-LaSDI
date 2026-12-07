import torch
import torch.nn as nn

from typing import Callable, Optional, Tuple

import sys
import time
import numpy as np


class architecture(nn.Module):
    def __init__(self,N_lat):
        super().__init__()
        
        self.layer1 = torch.nn.Linear(25600*2,512,bias=True)
        nn.init.xavier_uniform_(self.layer1.weight.data)
        nn.init.zeros_(self.layer1.bias.data)
        
        self.layer2 = torch.nn.Linear(512,256,bias=True)
        nn.init.xavier_uniform_(self.layer2.weight.data)
        nn.init.zeros_(self.layer2.bias.data)
        
        self.layer3 = torch.nn.Linear(256,128,bias=True)
        nn.init.xavier_uniform_(self.layer3.weight.data)
        nn.init.zeros_(self.layer3.bias.data)
        
        self.layer4 = torch.nn.Linear(128,64,bias=True)
        nn.init.xavier_uniform_(self.layer4.weight.data)
        nn.init.zeros_(self.layer4.bias.data)
        
        self.layer5 = torch.nn.Linear(64,N_lat,bias=True)
        nn.init.xavier_uniform_(self.layer5.weight.data)
        nn.init.zeros_(self.layer5.bias.data)
        
        self.layer6 = torch.nn.Linear(N_lat,64,bias=True)
        nn.init.xavier_uniform_(self.layer6.weight.data)
        nn.init.zeros_(self.layer6.bias.data)
        
        self.layer7 = torch.nn.Linear(64,128,bias=True)
        nn.init.xavier_uniform_(self.layer7.weight.data)
        nn.init.zeros_(self.layer7.bias.data)
        
        self.layer8 = torch.nn.Linear(128,256,bias=True)
        nn.init.xavier_uniform_(self.layer8.weight.data)
        nn.init.zeros_(self.layer8.bias.data)
        
        self.layer9 = torch.nn.Linear(256,512,bias=True)
        nn.init.xavier_uniform_(self.layer9.weight.data)
        nn.init.zeros_(self.layer9.bias.data)
        
        self.layer10 = torch.nn.Linear(512,25600*2,bias=True)
        nn.init.xavier_uniform_(self.layer10.weight.data)
        nn.init.zeros_(self.layer10.bias.data)
        
        
    def encode(self,x,batchSize):
        
        x = x.reshape((batchSize,25600*2))
        
        x = torch.nn.functional.elu(self.layer1(x))
        x = torch.nn.functional.elu(self.layer2(x))
        x = torch.nn.functional.elu(self.layer3(x))
        x = torch.nn.functional.elu(self.layer4(x))
        x = self.layer5(x)
        
        return x
    
    
    def decode(self,x,batchSize):
        
        x = torch.nn.functional.elu(self.layer6(x))
        x = torch.nn.functional.elu(self.layer7(x))
        x = torch.nn.functional.elu(self.layer8(x))
        x = torch.nn.functional.elu(self.layer9(x))
        x = self.layer10(x)
        x = x.reshape((batchSize,25600,2))
        
        return x
    

def trainModel(model, optimizer, w_train, w_val, batchSize, maxEpoch, N_lat):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        
    model = model.to(device)
    
    train_loss_hist = np.zeros((maxEpoch))
    val_loss_hist = np.zeros((maxEpoch))
    ns_train = w_train.size()[0]
    ns_val = w_val.size()[0]
    
    train_set = np.arange(ns_train)
    val_set = np.arange(ns_val)
    
    w_train = w_train.to(device)
    w_val = w_val.to(device)
    
    
    for epoch in range(maxEpoch):
        t1 = time.time()
        np.random.shuffle(train_set)
        for i in range(49):
            optimizer.zero_grad()
            train_set_r = train_set[i*batchSize:(i+1)*batchSize]
        
            np.random.shuffle(val_set)
            val_set_r = val_set[0:batchSize]
        
            ## train loss
            inputs = w_train[train_set_r,:,:]
            x_lat = model.encode(inputs,batchSize)
            x_pred = model.decode(x_lat,batchSize)
            x_target = w_train[train_set_r,:,:]
            loss = torch.linalg.norm(x_pred - x_target)
            loss = loss*loss
            
            loss.backward()
            optimizer.step()
            
        
        ## validation loss
        inputs = w_val[val_set_r,:,:]
        x_lat = model.encode(inputs,batchSize)
        x_pred = model.decode(x_lat,batchSize)
        x_target = w_val[val_set_r,:,:]
        val_loss = torch.linalg.norm(x_pred - x_target)
        val_loss = val_loss*val_loss
        
        t2 = time.time()
        print('epoch: ', epoch, ' train loss: ', loss.cpu().detach().numpy(), ', validation loss: ', val_loss.cpu().detach().numpy(), 't2-t1: ', t2-t1)
        
        train_loss_hist[epoch] = loss.cpu().detach().clone().numpy()
        val_loss_hist[epoch] = val_loss.cpu().detach().clone().numpy()
        
        
        torch.save(model, 'Kobayashi_MLP_full_' + str(N_lat))
        
    return model



def loadDataTotal(numVal, N):
    
    
    
    x_hist_in = torch.tensor(np.load('Kobayashi_x_hist_imp_May5_full.npy'),dtype=torch.float32)
    ns = x_hist_in.size(dim=0)
    Nt = x_hist_in.size(dim=2)
    
    
    x_hist = torch.zeros(ns*Nt,N,2)
    for i in range(ns):
        x_hist[i*Nt:(i+1)*Nt,:,0] = x_hist_in[i,:N,:].T
        x_hist[i*Nt:(i+1)*Nt,:,1] = x_hist_in[i,N:,:].T
    
    
    total_set = np.arange(ns*Nt)
    np.random.shuffle(total_set)
    
    train_set = total_set[numVal:]
    val_set = total_set[:numVal]
    
    x_val = x_hist[val_set,:,:]
    x_train = x_hist[train_set,:,:]
    
    
    return x_train, x_val


def defineModel(N_lat):
    model = architecture(N_lat)
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
    
    return model, optimizer


if __name__=="__main__":
    
    N_lat = int(sys.argv[1])
    N = 25600
    ns = 1
    numVal = 20
    batchSize = 20
    maxEpoch = 2500
    
    
    x_train, x_val = loadDataTotal(numVal, N)
    
    model, optimizer = defineModel(N_lat)
    
    model = trainModel(model, optimizer, x_train, x_val, batchSize, maxEpoch, N_lat)
