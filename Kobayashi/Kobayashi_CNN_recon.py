import numpy as np
import torch
import torch.nn as nn
from typing import Callable, Optional, Tuple
from torch import Tensor



    
    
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
    model = torch.load('Kobayashi_CNN_full_' + str(N_lat),weights_only=False)
    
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