import torch
import torch.nn as nn

from typing import Callable, Optional, Tuple
from torch import Tensor

import sys
import time
import numpy as np


class architecture(nn.Module):
    def __init__(self,M):
        super().__init__()

        self.conv1 = torch.nn.Conv2d(in_channels=2,out_channels=16,kernel_size=5,stride=2,padding=2)
        nn.init.xavier_uniform_(self.conv1.weight.data)
        nn.init.zeros_(self.conv1.bias.data)

        self.conv2 = torch.nn.Conv2d(in_channels=16,out_channels=32,kernel_size=5,stride=2,padding=2)
        nn.init.xavier_uniform_(self.conv2.weight.data)
        nn.init.zeros_(self.conv2.bias.data)

        self.conv3 = torch.nn.Conv2d(in_channels=32,out_channels=64,kernel_size=5,stride=2,padding=2)
        nn.init.xavier_uniform_(self.conv3.weight.data)
        nn.init.zeros_(self.conv3.bias.data)

        self.conv4 = torch.nn.Conv2d(in_channels=64,out_channels=128,kernel_size=5,stride=2,padding=2)
        nn.init.xavier_uniform_(self.conv4.weight.data)
        nn.init.zeros_(self.conv4.bias.data)

        self.linear1 = torch.nn.Linear(128*10*10,M)
        nn.init.xavier_uniform_(self.linear1.weight.data)
        nn.init.zeros_(self.linear1.bias.data)

        self.linear2 = torch.nn.Linear(M,128*10*10)
        nn.init.xavier_uniform_(self.linear2.weight.data)
        nn.init.zeros_(self.linear2.bias.data)

        self.conv5 = torch.nn.ConvTranspose2d(128,64,kernel_size=5,stride=2,padding=2,output_padding=1)
        nn.init.xavier_uniform_(self.conv5.weight.data)
        nn.init.zeros_(self.conv5.bias.data)

        self.conv6 = torch.nn.ConvTranspose2d(64,32,kernel_size=5,stride=2,padding=2,output_padding=1)
        nn.init.xavier_uniform_(self.conv6.weight.data)
        nn.init.zeros_(self.conv6.bias.data)

        self.conv7 = torch.nn.ConvTranspose2d(32,16,kernel_size=5,stride=2,padding=2,output_padding=1)
        nn.init.xavier_uniform_(self.conv7.weight.data)
        nn.init.zeros_(self.conv7.bias.data)
 
        self.conv8 = torch.nn.ConvTranspose2d(16,2,kernel_size=5,stride=2,padding=2,output_padding=1)
        nn.init.xavier_uniform_(self.conv8.weight.data)
        nn.init.zeros_(self.conv8.bias.data)


    def encode(self, x, N_grid_x, batchSize):
        
        x = x.transpose(1,2)
        x = x.reshape((batchSize, 2, N_grid_x, N_grid_x))
        x = torch.nn.functional.elu(self.conv1(x))
        x = torch.nn.functional.elu(self.conv2(x))
        x = torch.nn.functional.elu(self.conv3(x))
        x = torch.nn.functional.elu(self.conv4(x))
        x = x.reshape(batchSize, 128*10*10)
        x = self.linear1(x)
        return x

    def decode(self, x, N_grid_x, batchSize):
        x = torch.nn.functional.elu(self.linear2(x))
        x = x.reshape(batchSize, 128, 10, 10)
        x = torch.nn.functional.elu(self.conv5(x))
        x = torch.nn.functional.elu(self.conv6(x))
        x = torch.nn.functional.elu(self.conv7(x))
        x = self.conv8(x)
        
        x = x.reshape((batchSize,2,N_grid_x*N_grid_x))
        x = x.transpose(2,1)


        return x
    

    

def trainModel(model, optimizer, w_train, w_val, batchSize, maxEpoch, N_lat, N_grid_x):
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
            x_lat = model.encode(inputs,N_grid_x,batchSize)
            x_pred = model.decode(x_lat,N_grid_x,batchSize)
            x_target = w_train[train_set_r,:,:]
            loss = torch.linalg.norm(x_pred - x_target)
            loss = loss*loss
            
            loss.backward()
            optimizer.step()
            
        
        ## validation loss
        inputs = w_val[val_set_r,:,:]
        x_lat = model.encode(inputs,N_grid_x,batchSize)
        x_pred = model.decode(x_lat,N_grid_x,batchSize)
        x_target = w_val[val_set_r,:,:]
        val_loss = torch.linalg.norm(x_pred - x_target)
        val_loss = val_loss*val_loss
        
        t2 = time.time()
        print('epoch: ', epoch, ' train loss: ', loss.cpu().detach().numpy(), ', validation loss: ', val_loss.cpu().detach().numpy(), 't2-t1: ', t2-t1)
        
        train_loss_hist[epoch] = loss.cpu().detach().clone().numpy()
        val_loss_hist[epoch] = val_loss.cpu().detach().clone().numpy()
        
        
        
        
        torch.save(model, 'Kobayashi_CNN_full_' + str(N_lat))
        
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
    N_grid_x = 160
    ns = 1
    numVal = 20
    batchSize = 20
    maxEpoch = 2500
    
    
    x_train, x_val = loadDataTotal(numVal, N)
    
    model, optimizer = defineModel(N_lat)
    
    model = trainModel(model, optimizer, x_train, x_val, batchSize, maxEpoch, N_lat, N_grid_x)
