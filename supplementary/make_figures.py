from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from exact_fields import cw_fields,double_pole,rogue_explicit
ROOT=Path(__file__).resolve().parent.parent;OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'figure.constrained_layout.use':True})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),dpi=220)
    fig.savefig(OUT/(name+'.png'),dpi=160)
    plt.close(fig)
def pair(X,T,Z,name,title,xlabel='x'):
    fig=plt.figure(figsize=(11,4.5))
    ax=fig.add_subplot(121,projection='3d');ax.plot_surface(X[::3,::2],T[::3,::2],Z[::3,::2],rcount=100,ccount=181,cmap='viridis',linewidth=0,rasterized=True)
    ax.set(xlabel=xlabel,ylabel='t',zlabel=r'$|E|^2$',title='(a) Intensity surface')
    ax=fig.add_subplot(122);im=ax.pcolormesh(X,T,Z,shading='auto',cmap='viridis',rasterized=True);fig.colorbar(im,ax=ax,label=r'$|E|^2$');ax.set(xlabel=xlabel,ylabel='t',title='(b) Intensity map')
    fig.suptitle(title);save(fig,name)

def main():
    xx=np.linspace(-8,8,481);tt=np.linspace(-1.2,1.2,361);X,T=np.meshgrid(xx,tt);E,p,e=double_pole(X,T)
    fig=plt.figure(figsize=(11,7))
    for j,(Z,label) in enumerate([(abs(E)**2,r'$|E|^2$'),(e,r'$\eta$')]):
        ax=fig.add_subplot(2,2,2*j+1,projection='3d');ax.plot_surface(X[::3,::2],T[::3,::2],Z[::3,::2],rcount=121,ccount=241,cmap='viridis',linewidth=0,rasterized=True);ax.set(xlabel='x',ylabel='t',zlabel=label)
        ax=fig.add_subplot(2,2,2*j+2);im=ax.pcolormesh(X,T,Z,shading='auto',cmap='viridis',rasterized=True);fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x',ylabel='t')
    fig.suptitle('Confluent double-pole wave: optical intensity and population inversion');save(fig,'fig1_double_pole')
    xx=np.linspace(-6,6,361);tt=np.linspace(-.55,.55,301);Y,T=np.meshgrid(xx,tt)
    E,_,_=cw_fields(Y+6.7*T,T,beta=1.);pair(Y,T,abs(E)**2,'fig2_KM','Kuznetsov--Ma type breather in the moving frame','y = x - 6.7 t')
    xx=np.linspace(-2*np.pi,2*np.pi,481);tt=np.linspace(-.4,.4,301);Y,T=np.meshgrid(xx,tt)
    E,_,_=cw_fields(Y+6*T,T,beta=np.sqrt(3)/2,d=1.);pair(Y,T,abs(E)**2,'fig3_AB','Akhmediev type breather in the moving frame','y = x - 6 t')
    xx=np.linspace(-4,4,361);tt=np.linspace(-.5,.5,301);X,T=np.meshgrid(xx,tt);E,p,e=cw_fields(X,T,beta=.5)
    pair(X,T,abs(E)**2,'fig4_rogue','Rational branch-point wave; peak intensity 2.25')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,Z,label in zip(axs,[abs(p)**2,e],[r'$|p|^2$',r'$\eta$']):
        im=ax.pcolormesh(X,T,Z,shading='auto',cmap='viridis',rasterized=True);fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x',ylabel='t',title=label)
    save(fig,'fig7_rogue_material')
    result=json.loads((ROOT/'supplementary/pinn_results.json').read_text())
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for run in result['experiments']:
        h=run['history'];lab=f"{100*run['noise_fraction']:.0f}% noise"
        axs[0].plot([r['step'] for r in h],[r['omega'] for r in h],label=lab)
        axs[1].semilogy([r['step'] for r in h],[max(abs(r['omega']-.5)/.5,1e-8) for r in h],label=lab)
    axs[0].axhline(.5,color='black',linestyle='--',label='True detuning');axs[0].set(xlabel='Adam iteration',ylabel=r'$\widehat{\omega}$');axs[0].legend()
    axs[1].set(xlabel='Adam iteration',ylabel='Relative detuning error');axs[1].legend();save(fig,'fig5_pinn_omega')
    import torch
    from train_pinn import PINN,exact_rot
    model=PINN(np.zeros(5),np.ones(5));model.load_state_dict(torch.load(ROOT/'supplementary/pinn_1pct.pt',map_location='cpu',weights_only=True));model.eval()
    xx=np.linspace(-2,2,121);tt=np.linspace(-.15,.15,101);X,T=np.meshgrid(xx,tt)
    with torch.no_grad():pred=model.rot(torch.tensor(X.ravel()[:,None]),torch.tensor(T.ravel()[:,None])).numpy()
    exact=exact_rot(X.ravel(),T.ravel());truth=(exact[:,0]**2+exact[:,1]**2).reshape(X.shape);prediction=(pred[:,0]**2+pred[:,1]**2).reshape(X.shape)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,Z,title in zip(axs,[truth,prediction,abs(prediction-truth)],['Exact intensity','PINN intensity (1% noise)','Absolute intensity error']):
        kw={'vmin':0,'vmax':2.25} if title!='Absolute intensity error' else {}
        im=ax.pcolormesh(X,T,Z,shading='auto',cmap='viridis',rasterized=True,**kw);fig.colorbar(im,ax=ax);ax.set(xlabel='x',ylabel='t',title=title)
    save(fig,'fig6_pinn_field')
    print('Seven figure PDFs and PNGs generated.')
if __name__=='__main__':main()
