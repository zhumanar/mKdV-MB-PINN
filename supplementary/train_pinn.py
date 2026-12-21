"""CPU PINN pilot with measured (not prescribed) results.
Install torch, numpy, matplotlib. Run from any directory. Three complete noisy
five-component observation experiments; no claim of E-only identifiability.
"""
import os,time,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from exact_fields import cw_fields
OUT=Path(__file__).resolve().parent
DTYPE=torch.float64
torch.set_default_dtype(DTYPE);torch.set_num_threads(2)

def exact_rot(x,t):
    E,p,e=cw_fields(x,t,beta=.5);phase=np.exp(-1j*(2*x-9*t));E=E*phase;p=p*phase
    return np.column_stack([E.real,E.imag,p.real,p.imag,e])

class PINN(nn.Module):
    def __init__(self,mean,scale):
        super().__init__();layers=[nn.Linear(2,32),nn.Tanh()]
        for _ in range(3):layers += [nn.Linear(32,32),nn.Tanh()]
        layers += [nn.Linear(32,5)];self.net=nn.Sequential(*layers)
        self.register_buffer('mean',torch.tensor(mean));self.register_buffer('scale',torch.tensor(scale))
        self.omega=nn.Parameter(torch.tensor(.1))
    def normalized(self,x,t):return self.net(torch.cat([x/2,t/.15],dim=1))
    def rot(self,x,t):return self.normalized(x,t)*self.scale+self.mean
    def physical(self,x,t):
        y=self.rot(x,t);ph=2*x-9*t;c=torch.cos(ph);s=torch.sin(ph)
        u=y[:,0:1]*c-y[:,1:2]*s;v=y[:,0:1]*s+y[:,1:2]*c
        m=y[:,2:3]*c-y[:,3:4]*s;n=y[:,2:3]*s+y[:,3:4]*c
        return u,v,m,n,y[:,4:5]
    def residuals(self,x,t):
        u,v,m,n,e=self.physical(x,t)
        def D(z,coord):return torch.autograd.grad(z,coord,torch.ones_like(z),create_graph=True)[0]
        ux=D(u,x);vx=D(v,x);mag=u*u+v*v
        return (D(u,t)-D(D(ux,x),x)-6*mag*ux-2*m,
                D(v,t)-D(D(vx,x),x)-6*mag*vx-2*n,
                D(m,x)-2*u*e+2*self.omega*n,
                D(n,x)-2*v*e-2*self.omega*m,
                D(e,x)+2*(u*m+v*n))

def run(noise):
    torch.manual_seed(42);rng=np.random.default_rng(42)
    xt=rng.uniform([-2,-.15],[2,.15],(1000,2));clean=exact_rot(xt[:,0],xt[:,1]);mean=clean.mean(0);scale=clean.std(0)
    obs=clean+noise*scale*rng.standard_normal(clean.shape)
    model=PINN(mean,scale)
    x=torch.tensor(xt[:,0:1]);t=torch.tensor(xt[:,1:2]);target=torch.tensor((obs-mean)/scale)
    coll=rng.uniform([-2,-.15],[2,.15],(384,2));xf=torch.tensor(coll[:,0:1],requires_grad=True);tf=torch.tensor(coll[:,1:2],requires_grad=True)
    opt=torch.optim.Adam([{'params':model.net.parameters(),'lr':1e-3},{'params':[model.omega],'lr':5e-3}])
    start=time.time();hist=[]
    def loss_fn(physics):
        ld=((model.normalized(x,t)-target)**2).mean()
        if not physics:return ld,ld,torch.tensor(0.)
        rr=model.residuals(xf,tf);lp=sum((r/s)**2 for r,s in zip(rr,[100,100,10,10,10]));lp=lp.mean()
        return ld+lp,ld,lp
    for step in range(4501):
        opt.zero_grad(set_to_none=True);xf.grad=None;tf.grad=None
        loss,ld,lp=loss_fn(step>=1000);loss.backward();opt.step()
        if step%250==0:
            rec={'step':step,'omega':float(model.omega.detach()),'loss_data':float(ld.detach()),'loss_pde':float(lp.detach()),'seconds':time.time()-start};hist.append(rec)
            print('noise',noise,rec,flush=True)
    # A deterministic full-batch quasi-Newton refinement uses the same loss.
    opt2=torch.optim.LBFGS(model.parameters(),max_iter=350,lr=.5,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12,history_size=30)
    def closure():
        opt2.zero_grad(set_to_none=True);xf.grad=None;tf.grad=None
        loss,_,_=loss_fn(True);loss.backward();return loss
    opt2.step(closure)
    xx,tt=np.meshgrid(np.linspace(-2,2,61),np.linspace(-.15,.15,61));truth=exact_rot(xx.ravel(),tt.ravel())
    with torch.no_grad():pred=model.rot(torch.tensor(xx.ravel()[:,None]),torch.tensor(tt.ravel()[:,None])).numpy()
    def rel(cols):return float(np.linalg.norm(pred[:,cols]-truth[:,cols])/np.linalg.norm(truth[:,cols]))
    result={'noise_fraction':noise,'omega_true':.5,'omega_estimate':float(model.omega.detach()),'omega_relative_error':abs(float(model.omega.detach())-.5)/.5,'E_relative_L2':rel(slice(0,2)),'p_relative_L2':rel(slice(2,4)),'eta_relative_L2':rel(slice(4,5)),'elapsed_seconds':time.time()-start,'history':hist}
    suffix=str(int(noise*100));torch.save(model.state_dict(),OUT/f'pinn_{suffix}pct.pt')
    (OUT/f'pinn_{suffix}pct.json').write_text(json.dumps(result,indent=2))
    print('RESULT',json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
    return result

if __name__=='__main__':
    results=[run(n) for n in [0.,.01,.03]]
    (OUT/'pinn_results.json').write_text(json.dumps({'architecture':[2,32,32,32,32,5],'seed':42,'observed_components':'Re E, Im E, Re p, Im p, eta after removal of known carrier','domain':[[-2,2],[-.15,.15]],'data_count':1000,'collocation_count':384,'dtype':'float64','Adam_iterations':4501,'LBFGS_max_iterations':350,'test_grid':[61,61],'experiments':results},indent=2))
