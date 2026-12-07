import numpy as np
import torch
import torch.nn as nn
from typing import Callable, Optional, Tuple
from torch import Tensor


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


alpha = .9
gamma = 10
a = 0.01
K = 1
tau = .0003
eps = .01
Delta = 1.

dt = .00002
Nt = 501 
nSol = 1


tol = 1e-6

nStep = 160
N_grid_x = nStep
x = np.linspace(0,1,nStep)
y = np.linspace(0,1,nStep)
dx = x[1] - x[0]


Nx = np.shape(x)[0]
Ny = Nx
N = Nx*Ny

X, Y = np.meshgrid(x, y)
coords = np.vstack([X.ravel(), Y.ravel()]).T


intInd = np.where((coords[:,0] != 0) & (coords[:,1] != 0) & (coords[:,0] != 1) & (coords[:,1] != 1))[0]
leftInd = (np.where((coords[:,0] == 0))[0]).tolist()
rightInd = (np.where((coords[:,0] == 1))[0]).tolist()
bottomInd = (np.where((coords[:,1] == 0))[0]).tolist()
topInd = (np.where((coords[:,1] == 1))[0]).tolist()

bottomInd.remove(Nx-1)
rightInd.remove(N-1)
topInd.remove(N-Nx)
leftInd.remove(0)

boundInd = bottomInd + rightInd + topInd + leftInd
boundInd = np.array(boundInd)

x_hist_in = torch.tensor(np.load('Kobayashi_x_hist_imp_May5_full.npy'),dtype=torch.float32)
        

nSol = np.shape(x_hist_in)[0]

x_hist = np.zeros((2*N,nSol*Nt))

for i in range(nSol):
    x_hist[:,i*Nt:(i+1)*Nt] = x_hist_in[i,:,:]
    

cuda = torch.device('cuda')

for i in range(5):
    N_lat = 3+i
    reconError = np.zeros(nSol)
    model = torch.load('Kobayashi_May5_full_' + str(N_lat),weights_only=False)
    
    x_hist_in = torch.tensor(x_hist_in)
    
    
    x_hat_test = torch.zeros((nSol,N_lat,Nt),device=cuda)
    eBatSize = 50
    numEbat = int(Nt/eBatSize)
    
    for sol in range(nSol):
        x_hist = torch.zeros((Nt,N,2),device=cuda)
        x_hist[:,:,0] = (x_hist_in[sol,:N,:].T).to(cuda)
        x_hist[:,:,1] = (x_hist_in[sol,N:,:].T).to(cuda)
        
        for eBat in range(numEbat):
            x_hat_test[sol,:,eBat*eBatSize:(eBat+1)*eBatSize] = (model.encode(x_hist[eBat*eBatSize:(eBat+1)*eBatSize,:,:], N_grid_x, eBatSize)).detach().T
        x_hat_test[sol,:,numEbat*eBatSize:] = (model.encode(x_hist[numEbat*eBatSize:,:,:], N_grid_x, Nt-numEbat*eBatSize)).detach().T
        
    
        
        x_approx = torch.zeros((Nt,N,2))
        dBatSize = 50
        numDbat = int(Nt/dBatSize)
        
        x_hat_test = torch.tensor(x_hat_test,device=torch.device('cuda'))
        for dBat in range(numDbat):
            x_approx[dBat*dBatSize:(dBat+1)*dBatSize,:,:] = (model.decode(x_hat_test[sol,:,dBat*dBatSize:(dBat+1)*dBatSize].T, N_grid_x, dBatSize)).detach()
        x_approx[numDbat*dBatSize:,:,:] = (model.decode(x_hat_test[sol,:,numDbat*dBatSize:].T, N_grid_x, Nt-numDbat*dBatSize)).detach()
        
        x_approx = x_approx.detach().cpu()
        x_hat_test = x_hat_test.cpu()
        
        x_hist_approx = np.zeros((2*N,Nt))
        x_hist_approx[:N,:] = (x_approx[:,:,0]).T.detach().numpy()
        x_hist_approx[N:,:] = (x_approx[:,:,1]).T.detach().numpy()
    
        x_hist_in = x_hist_in.detach().cpu().numpy()
        reconError[sol] = np.linalg.norm(x_hist_approx[:,:]-x_hist_in[sol,:,:],'fro')/np.linalg.norm(x_hist_in[sol,:,:],'fro')
        x_hist_in = torch.tensor(x_hist_in)
    
    print(reconError)
    np.save('Kobayashi_solutions/Kobayashi_CNN_recon_'+str(N_lat),reconError)