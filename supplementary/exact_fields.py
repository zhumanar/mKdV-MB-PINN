"""Exact fields for Et=Exxx+6|E|^2 Ex+2p and the Bloch equations.
All functions broadcast numpy x,t and return E,p,real eta.
"""
import numpy as np

def dress(seed,psi,mu,omega):
    E,p,eta=seed
    shape=np.broadcast_shapes(np.shape(E),np.shape(psi)[:-1])
    psi=np.broadcast_to(psi,shape+(2,));norm=np.sum(abs(psi)**2,axis=-1)
    P=psi[..., :,None]*psi.conjugate()[...,None,:]/norm[...,None,None]
    E=np.broadcast_to(E,shape)+(-2j*(mu-mu.conjugate()))*P[...,0,1]
    K=np.empty(shape+(2,2),complex);K[...,0,0]=eta;K[...,1,1]=-eta;K[...,0,1]=-p;K[...,1,0]=-np.conjugate(p)
    eye=np.broadcast_to(np.eye(2,dtype=complex),shape+(2,2))
    T=(-omega-mu.conjugate())*eye-(mu-mu.conjugate())*P
    new=T@K@np.linalg.inv(T)
    return E,-new[...,0,1],new[...,0,0].real

def soliton(x,t,alpha=.5,beta=1.,omega=1.5):
    x,t=np.broadcast_arrays(x,t);D=(alpha+omega)**2+beta**2
    z=2*beta*x+(8*beta*(beta**2-3*alpha**2)+2*beta/D)*t
    th=-2*alpha*x+(8*alpha*(alpha**2-3*beta**2)+2*(alpha+omega)/D)*t
    sech=1/np.cosh(z);phase=np.exp(1j*th)
    return 2*beta*sech*phase,2*beta/D*sech*(1j*(alpha+omega)-beta*np.tanh(z))*phase,1-2*beta**2/D*sech**2

def cw_fields(x,t,beta=1.,d=.5,b=2.,omega=.5):
    x,t=np.broadcast_arrays(x,t);mu=complex(-b/2,beta)
    f=2/(2*omega-b);a=-b**3+6*d*d*b+2*f
    rho=b*x+a*t;phase=np.exp(1j*rho);g=np.exp(.5j*rho)
    Omega=-4*mu**2+2*b*mu+2*d*d-b*b+f/(mu+omega)
    ss=x+Omega*t;nu2=(mu+b/2)**2+d*d
    Q=np.array([[-1j*(mu+b/2),d],[-d,1j*(mu+b/2)]],complex)
    vv=np.array([1.,1.]);Av=Q@vv
    if abs(nu2)<1e-14:
        phi=vv+ss[...,None]*Av
    else:
        nu=np.sqrt(nu2+0j);phi=np.cos(nu*ss)[...,None]*vv+(np.sin(nu*ss)/nu)[...,None]*Av
    psi=phi*np.stack([g,g.conjugate()],axis=-1)
    return dress((d*phase,1j*f*d*phase,np.ones(x.shape)),psi,mu,omega)

def rogue_explicit(x,t):
    x,t=np.broadcast_arrays(x,t);X=x-8.5*t;D=1+X*X+64*t*t
    return (2*(1+8j*t)/D-.5)*np.exp(1j*(2*x-9*t))

def double_pole(x,t,alpha=.5,beta=1.,omega=1.5):
    x,t=np.broadcast_arrays(x,t);mu=complex(alpha,beta);lc=mu.conjugate();shape=x.shape
    W=-1j*mu*x+(4j*mu**3+1j/(mu+omega))*t
    Wp=-1j*x+(12j*mu**2-1j/(mu+omega)**2)*t
    # A common row scale leaves the interpolation system invariant.
    u=np.exp(W-abs(W.real));v=np.exp(-W-abs(W.real));up=Wp*u;vp=-Wp*v
    uc,vc,upc,vpc=u.conjugate(),v.conjugate(),up.conjugate(),vp.conjugate()
    M=np.stack([np.stack([u,v,mu*u,mu*v],axis=-1),np.stack([-vc,uc,-lc*vc,lc*uc],axis=-1),np.stack([up,vp,u+mu*up,v+mu*vp],axis=-1),np.stack([-vpc,upc,-vc-lc*vpc,uc+lc*upc],axis=-1)],axis=-2)
    d1=np.stack([mu*mu*u,-lc*lc*vc,2*mu*u+mu*mu*up,-2*lc*vc-lc*lc*vpc],axis=-1)
    d2=np.stack([mu*mu*v,lc*lc*uc,2*mu*v+mu*mu*vp,2*lc*uc+lc*lc*upc],axis=-1)
    coeff=-np.linalg.solve(M,np.stack([d1,d2],axis=-1))
    E=2j*coeff[...,3,0];la=-omega
    T=np.empty(shape+(2,2),complex)
    T[...,0,0]=la*la+coeff[...,0,0]+la*coeff[...,2,0]
    T[...,0,1]=coeff[...,1,0]+la*coeff[...,3,0]
    T[...,1,0]=coeff[...,0,1]+la*coeff[...,2,1]
    T[...,1,1]=la*la+coeff[...,1,1]+la*coeff[...,3,1]
    K=np.array([[1,0],[0,-1]],complex);new=T@K@np.linalg.inv(T)
    return E,-new[...,0,1],new[...,0,0].real

if __name__=='__main__':
    print('Rogue center E,p,eta:',cw_fields(0.,0.,beta=.5))
    print('Double pole center:',double_pole(0.,0.))
    for name,kw in [('KM',dict(beta=1)),('AB',dict(beta=np.sqrt(3)/2,d=1)),('RW',dict(beta=.5))]:
        E,p,e=cw_fields(.2,.03,**kw);d=kw.get('d',.5);f=-2
        print(name,'Bloch invariant error',e*e+abs(p)**2-(1+f*f*d*d))
