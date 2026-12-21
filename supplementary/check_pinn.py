"""Evaluate held-out residuals and invariants from saved checkpoints."""
from pathlib import Path
import json
import numpy as np
import torch
from train_pinn import PINN,exact_rot
OUT=Path(__file__).resolve().parent
results=[]
xx,tt=np.meshgrid(np.linspace(-2,2,61),np.linspace(-.15,.15,61));pts=np.column_stack([xx.ravel(),tt.ravel()]);truth=exact_rot(pts[:,0],pts[:,1])
for noise in [0,1,3]:
    model=PINN(np.zeros(5),np.ones(5));model.load_state_dict(torch.load(OUT/f'pinn_{noise}pct.pt',map_location='cpu',weights_only=True))
    rr=[];pred=[]
    for batch in np.array_split(pts,16):
        x=torch.tensor(batch[:,0:1],requires_grad=True);t=torch.tensor(batch[:,1:2],requires_grad=True)
        r=model.residuals(x,t);rr.append(np.column_stack([v.detach().numpy().ravel() for v in r]));pred.append(model.rot(x,t).detach().numpy())
    r=np.concatenate(rr);p=np.concatenate(pred)
    item={'noise_percent':noise,'residual_RMS':[float(v) for v in np.sqrt((r*r).mean(0))],'material_invariant_RMS':float(np.sqrt(np.mean((p[:,4]**2+p[:,2]**2+p[:,3]**2-2)**2))),'field_E_L2':float(np.linalg.norm(p[:,:2]-truth[:,:2])/np.linalg.norm(truth[:,:2]))}
    results.append(item);print(item)
(OUT/'pinn_diagnostics.json').write_text(json.dumps({'heldout_grid':[61,61],'torch_version':torch.__version__,'numpy_version':np.__version__,'residual_order':['Rq_real','Rq_imag','Rp_real','Rp_imag','Reta'],'results':results},indent=2))
