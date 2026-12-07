import numpy as np
import sys
import time

import torch
import torch.nn as nn

from typing import Callable, Optional, Tuple

import warnings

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


def getLasdiOperators(lamb,D,R):
    Gamma = np.zeros((1+N_lat+int((N_lat+1)*N_lat/2),1+N_lat+int((N_lat+1)*N_lat/2)))
    Gamma[0,0] = 10**lamb[0]
    Gamma[1:N_lat+1,1:N_lat+1] = 10**lamb[0]*np.eye(N_lat)
    Gamma[N_lat+1:,N_lat+1:] = 10**lamb[1]*np.eye(int((N_lat+1)*N_lat/2))
    
    
    D = D.T
    
    LHS = D.T@D + Gamma.T@Gamma
    RHS = D.T@R.T
    Ot = np.linalg.solve(LHS,RHS)

    O = Ot.T
    C = O[:,0]
    A = O[:,1:N_lat+1]
    F = O[:,N_lat+1:]
    
    return C, A, F



def getLasdiSolBE(C,A,F,x_init,N_lat,Nt,dt):
    tol = 1e-6
    x_hat_opInf = np.zeros((N_lat,Nt))
    x_hat_opInf[:,0] = x_init
    
    
    for t in range(Nt-1):
        x_hat_curr = x_hat_opInf[:,t]
        x_hat_next = x_hat_opInf[:,t]
        
        iterCount = 0
        while True:
            x_hat_sq = np.zeros((int(N_lat*(N_lat+1)/2)))
            dsq_dxhat = np.zeros((int(N_lat*(N_lat+1)/2),N_lat))
            count = 0
            for j in range(N_lat):
                for k in range(j+1):
                    x_hat_sq[count] = x_hat_next[j]*x_hat_next[k]
                    dsq_dxhat[count,j] += x_hat_next[k]
                    dsq_dxhat[count,k] += x_hat_next[j]
                    count += 1
            
            r = x_hat_next - x_hat_curr - dt*(C + A@x_hat_next + F@x_hat_sq)
            J = np.eye(N_lat) - dt*(A + F@dsq_dxhat)
            
            if np.linalg.norm(r)>tol:
                x_hat_next = x_hat_next - np.linalg.solve(J,r)
                iterCount+=1
                if iterCount==100:
                    print('failed')
                    return x_hat_opInf
            else:
                x_hat_opInf[:,t+1] = x_hat_next
                break
                
            
    return x_hat_opInf


def getLasdiError(lamb,D,R,x_hat_train,N_lat,Nt,dt):
    
    C, A, F = getLasdiOperators(lamb,D,R)
        
    x_hat_opInf = np.zeros((25,N_lat,Nt))
    x_hat_trainFlat = np.zeros((N_lat,25*Nt))
    x_hat_opInfFlat = np.zeros((N_lat,25*Nt))
    
    for sol in range(25):
        x_hat_opInf[sol,:,0] = x_hat_train[sol,:,0]
        
        for t in range(Nt-1):
            x_hat_sq = np.zeros((int(N_lat*(N_lat+1)/2)))
            count = 0
            for j in range(N_lat):
                for k in range(j+1):
                    x_hat_sq[count] = x_hat_opInf[sol,j,t]*x_hat_opInf[sol,k,t]
                    count += 1
            
            x_hat_opInf[sol,:,t+1] = x_hat_opInf[sol,:,t] + dt*(C + A@x_hat_opInf[sol,:,t] + F@x_hat_sq)
            
        x_hat_trainFlat[:,sol*Nt:(sol+1)*Nt] = x_hat_train[sol,:,:]
        x_hat_opInfFlat[:,sol*Nt:(sol+1)*Nt] = x_hat_opInf[sol,:,:]
    
    
    error = np.linalg.norm(x_hat_opInfFlat-x_hat_trainFlat,'fro')/np.linalg.norm(x_hat_trainFlat,'fro')
    if np.isnan(error):
        error = 1e8
        
    return error


def getLasdiErrorBE(lamb,D,R,x_hat_train,N_lat,Nt,dt):
    
    C, A, F = getLasdiOperators(lamb,D,R)
    
    x_hat_opInf = np.zeros((25,N_lat,Nt))
    x_hat_trainFlat = np.zeros((N_lat,25*Nt))
    x_hat_opInfFlat = np.zeros((N_lat,25*Nt))
    
    for sol in range(25):
        x_hat_opInf[sol,:,0] = x_hat_train[sol,:,0]
        
        for t in range(Nt-1):
            x_hat_curr = x_hat_opInf[sol,:,t]
            x_hat_next = x_hat_opInf[sol,:,t]
            
            iterCount = 0
            while True:
                x_hat_sq = np.zeros((int(N_lat*(N_lat+1)/2)))
                dsq_dxhat = np.zeros((int(N_lat*(N_lat+1)/2),N_lat))
                count = 0
                for j in range(N_lat):
                    for k in range(j+1):
                        x_hat_sq[count] = x_hat_next[j]*x_hat_next[k]
                        dsq_dxhat[count,j] += x_hat_next[k]
                        dsq_dxhat[count,k] += x_hat_next[j]
                        count += 1
                
                r = x_hat_next - x_hat_curr - dt*(C + A@x_hat_next + F@x_hat_sq)
                J = np.eye(N_lat) - dt*(A + F@dsq_dxhat)
                
                if np.linalg.norm(r)>tol:
                    x_hat_next = x_hat_next - np.linalg.solve(J,r)
                    iterCount += 1
                else:
                    x_hat_opInf[sol,:,t+1] = x_hat_next
                    break
                
                if iterCount>100:
                    error = 1e8
                    return error
                
        
        x_hat_trainFlat[:,sol*Nt:(sol+1)*Nt] = x_hat_train[sol,:,:]
        x_hat_opInfFlat[:,sol*Nt:(sol+1)*Nt] = x_hat_opInf[sol,:,:]
        
    
    
    error = np.linalg.norm(x_hat_opInfFlat-x_hat_trainFlat,'fro')/np.linalg.norm(x_hat_trainFlat,'fro')

    return error



warnings.filterwarnings("ignore")

N_lat = int(sys.argv[1])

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

latDimToCanny = []
testSolsToCanny = []

lamb0_range = [-6,-8,-6,-8,1]
lamb1_range = [4,-8,4,3,3]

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

x_hist_in = np.load('Kobayashi_x_hist_imp_May5_full.npy')
x_hist_in_test = np.load('Kobayashi_x_hist_imp_May5_full_test.npy')
            

x_hist_in = x_hist_in[:,:,:Nt]
x_hist_in_test = x_hist_in_test[:,:,:Nt]

nSol = np.shape(x_hist_in)[0]

x_hist = np.zeros((2*N,nSol*Nt))

for i in range(nSol):
    x_hist[:,i*Nt:(i+1)*Nt] = x_hist_in[i,:,:]
    

cuda = torch.device('cuda')

model = torch.load('Kobayashi_MLP_full_' + str(N_lat),weights_only=False)

x_hist_in = torch.tensor(x_hist_in)

x_hat_train = torch.zeros((nSol,N_lat,Nt),device=cuda)
x_hat_dot_train = torch.zeros((nSol,N_lat,Nt),device=cuda)
D = torch.zeros((1+N_lat+int((N_lat+1)*N_lat/2), (Nt)*nSol))
R = torch.zeros((N_lat, (Nt)*nSol))

eBatSize = 50
numEbat = int(Nt/eBatSize)


for sol in range(nSol):
    x_hist = torch.zeros((Nt,N,2),device=cuda)
    x_hist[:,:,0] = (x_hist_in[sol,:N,:].T).to(cuda)
    x_hist[:,:,1] = (x_hist_in[sol,N:,:].T).to(cuda)
    
    for eBat in range(numEbat):
        x_hat_train[sol,:,eBat*eBatSize:(eBat+1)*eBatSize] = (model.encode(x_hist[eBat*eBatSize:(eBat+1)*eBatSize,:,:], eBatSize)).detach().T
    x_hat_train[sol,:,numEbat*eBatSize:] = (model.encode(x_hist[numEbat*eBatSize:,:,:], Nt-numEbat*eBatSize)).detach().T
    
    
    # for m=0, O(dt^2) forward
    R[:,sol*Nt] = (-3*x_hat_train[sol,:,0] + 4*x_hat_train[sol,:,1] - x_hat_train[sol,:,2])/(2*dt)
    
    # for m=1, O(dt^2) centered
    R[:,sol*Nt+1] = (x_hat_train[sol,:,2] - x_hat_train[sol,:,0])/(2*dt)
    
    # for m=2:end-2, O(dt^4) centered
    R[:,sol*Nt+2:(sol+1)*Nt-2] = (-x_hat_train[sol,:,4:] + 8*x_hat_train[sol,:,3:-1] - 8*x_hat_train[sol,:,1:-3] + x_hat_train[sol,:,:-4])/(12*dt)
    
    # for m=end-1, O(dt^2) centered
    R[:,(sol+1)*Nt-2] = (x_hat_train[sol,:,-1] - x_hat_train[sol,:,-3])/(2*dt)
    
    # for m=end, O(dt^2) backward
    R[:,(sol+1)*Nt-1] = (3*x_hat_train[sol,:,-1] - 4*x_hat_train[sol,:,-2] + x_hat_train[sol,:,-3])/(2*dt)
    
    
    D[0,sol*Nt:(sol+1)*Nt] = torch.ones((Nt))
    D[1:N_lat+1,sol*(Nt):(sol+1)*(Nt)] = x_hat_train[sol,:,:]
            
    count=0
    for j in range(N_lat):
        for k in range(j+1):
            D[N_lat+1+count,sol*Nt:(sol+1)*Nt] = x_hat_train[sol,j,:]*x_hat_train[sol,k,:]
            count += 1



D = D.numpy()
R = R.numpy()
x_hat_train = x_hat_train.cpu().numpy()

lamb = np.zeros(2)


lamb[0] = lamb0_range[N_lat-3]
lamb[1] = lamb1_range[N_lat-3]

C,A,F = getLasdiOperators(lamb,D,R)

x_hist_in_test = torch.tensor(x_hist_in_test)
nSol = x_hist_in_test.size(dim=0)
x_hat_test = torch.zeros((nSol,N_lat,Nt))

x_hist_in = torch.tensor(x_hist_in)

for sol in range(nSol):
    x_hist_test = torch.zeros((Nt,N,2),device=cuda)
    x_hist_test[:,:,0] = (x_hist_in_test[sol,:N,:].T).to(cuda)
    x_hist_test[:,:,1] = (x_hist_in_test[sol,N:,:].T).to(cuda)
 
    for eBat in range(numEbat):
        x_hat_test[sol,:,eBat*eBatSize:(eBat+1)*eBatSize] = (model.encode(x_hist_test[eBat*eBatSize:(eBat+1)*eBatSize,:,:], eBatSize)).detach().T
    x_hat_test[sol,:,numEbat*eBatSize:] = (model.encode(x_hist_test[numEbat*eBatSize:,:,:], Nt-numEbat*eBatSize)).detach().T
    

errors = np.zeros(nSol)
totalTime = np.zeros(nSol)
lowDimSolTime = np.zeros(nSol)
decodeTime = np.zeros(nSol)
encodeTime = np.zeros(nSol)

nRep = 1

x_hist_in_test = x_hist_in_test.detach().cpu().numpy()
x_hist_in = x_hist_in.detach().cpu().numpy()

a_all = [.3875, .3875, .3875, .3875, .4625, .4625, .4625, .4625, .5375, .5375, .5375, .5375, .6125, .6125, .6125, .6125]
b_all = [.3875, .4625, .5375, .6125, .3875, .4625, .5375, .6125, .3875, .4625, .5375, .6125, .3875, .4625, .5375, .6125]
    

for sol in range(nSol):
    for rep in range(nRep):
        t1 = time.time()
        a = a_all[sol]
        b = b_all[sol]
        
        r0 = .075
        r = np.sqrt(np.square(coords[:,0]-a) + np.square(coords[:,1]-b))
        phi_init = .5*(1 - np.tanh((r-r0)/(2*eps*np.sqrt(2))))
        U_init = Delta*phi_init
        x_init = torch.zeros((1,N,2),device=cuda)
        x_init[0,:,0] = torch.tensor(phi_init,dtype=torch.float32).to(cuda)
        x_init[0,:,1] = torch.tensor(U_init,dtype=torch.float32).to(cuda)
    
        x_hat_init = model.encode(x_init, 1).detach().cpu().flatten().numpy()
        t2 = time.time()
        encodeTime[sol] += t2-t1
    
        x_init = x_hat_test[sol,:,0]
        t1 = time.time()
        x_hat_opInf = getLasdiSolBE(C,A,F,x_init,N_lat,Nt,dt)
        t2 = time.time()
        lowDimSolTime[sol] += t2-t1
        x_hat_opInf = torch.tensor(x_hat_opInf,device=cuda,dtype=torch.float32)
    
        x_approx = torch.zeros((Nt,N,2))
        dBatSize = 50
        numDbat = int(Nt/dBatSize)
        
        t3 = time.time()
        x_hat_train = torch.tensor(x_hat_train,device=torch.device('cuda'))
        for dBat in range(numDbat):
            x_approx[dBat*dBatSize:(dBat+1)*dBatSize,:,:] = (model.decode(x_hat_opInf[:,dBat*dBatSize:(dBat+1)*dBatSize].T, dBatSize)).detach().cpu()
        x_approx[numDbat*dBatSize:,:,:] = (model.decode(x_hat_opInf[:,numDbat*dBatSize:].T, Nt-numDbat*dBatSize)).detach().cpu()
        
        t4 = time.time()
        decodeTime[sol] += t4-t3
        x_approx = x_approx.detach().cpu()
        x_hat_train = x_hat_train.cpu()
        
        x_hist_approx = np.zeros((2*N,Nt))
        x_hist_approx[:N,:] = (x_approx[:,:,0]).T
        x_hist_approx[N:,:] = (x_approx[:,:,1]).T
        
        if sol in testSolsToCanny and N_lat in latDimToCanny:
            np.save('Kobayashi_solutions/Kobayashi_MLP_LaSDI_'+str(N_lat) + '_testSol_'+str(sol), x_hat_opInf.detach().cpu().numpy())
      
    errors[sol] = np.linalg.norm(x_hist_approx[:,:]-x_hist_in_test[sol,:,:],'fro')/np.linalg.norm(x_hist_in_test[sol,:,:],'fro')
    

np.save('Kobayashi_solutions/MLP_LaSDI_'+str(N_lat)+'_errors_',errors)

