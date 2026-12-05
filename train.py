import time
import numpy as np
import torch
from data import samples

def fit(model,system,seed,device,steps=2500,batch=256,lr=.001):
    if steps < 1 or batch < 1 or lr <= 0:
        raise ValueError('steps, batch and learning rate must be positive')
    x,y=samples(system,4096,1000+seed)
    vx,vy=samples(system,1024,2000+seed)
    x=torch.from_numpy(x).to(device); y=torch.from_numpy(y).to(device)
    vx=torch.from_numpy(vx).to(device); vy=torch.from_numpy(vy).to(device)
    scale=y.square().mean(0).sqrt().clamp_min(.01)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    generator=torch.Generator(device=device).manual_seed(3000+seed)
    best=float('inf'); best_state=None; history=[]
    if device.type=='cuda': torch.cuda.synchronize()
    start=time.perf_counter()
    for step in range(steps):
        model.train()
        idx=torch.randint(len(x),(batch,),generator=generator,device=device)
        loss=((model(x[idx])-y[idx])/scale).square().mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if (step+1)%100==0 or step==steps-1:
            model.eval()
            with torch.no_grad(): val=((model(vx)-vy)/scale).square().mean().item()
            history.append({'step':step+1,'train_loss':loss.item(),'val_loss':val})
            if val<best:
                best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if device.type=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    model.load_state_dict(best_state)
    return history,elapsed,scale.detach().cpu().tolist()
