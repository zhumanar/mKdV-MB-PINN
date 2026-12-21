"""Independent mpmath differentiation of exact fields at 45 digits."""
import json
from pathlib import Path
import mpmath as m
m.mp.dps=45

def transform(seed,psi,mu,omega):
    E,p,e=seed;P=psi*psi.transpose_conj()/(psi.transpose_conj()*psi)[0]
    T=(-omega-m.conj(mu))*m.eye(2)-(mu-m.conj(mu))*P
    K=m.matrix([[e,-p],[-m.conj(p),-e]]);B=T*K*T**-1
    assert abs(m.im(B[0,0]))<m.mpf('1e-38')
    return E-2*m.j*(mu-m.conj(mu))*P[0,1],-B[0,1],m.re(B[0,0])

def soliton(x,t):
    mu=m.mpc('.5',1);w=m.mpf('1.5');F=-m.j*mu*x+(4*m.j*mu**3+m.j/(mu+w))*t
    return transform((0,0,1),m.matrix([m.exp(F),m.exp(-F)]),mu,w)

def cw(x,t,beta,d):
    beta=m.mpf(beta);d=m.mpf(d);b=m.mpf(2);w=m.mpf('.5');mu=m.mpc(-1,beta);f=-2;a=-b**3+6*d*d*b+2*f
    rho=b*x+a*t;G=m.diag([m.exp(m.j*rho/2),m.exp(-m.j*rho/2)])
    A=m.matrix([[-m.j*(mu+b/2),d],[-d,m.j*(mu+b/2)]]);v=m.matrix([1,1]);Omega=-4*mu**2+2*b*mu+2*d*d-b*b+f/(mu+w);ss=x+Omega*t;nu2=(mu+b/2)**2+d*d
    if abs(nu2)<m.mpf('1e-40'):phi=(m.eye(2)+ss*A)*v
    else:
        nu=m.sqrt(nu2);phi=(m.cos(nu*ss)*m.eye(2)+m.sin(nu*ss)/nu*A)*v
    phase=m.exp(m.j*rho)
    return transform((d*phase,m.j*f*d*phase,1),G*phi,mu,w)

def double(x,t):
    mu=m.mpc('.5',1);w=m.mpf('1.5');lc=m.conj(mu)
    F=-m.j*mu*x+(4*m.j*mu**3+m.j/(mu+w))*t;Fp=-m.j*x+(12*m.j*mu*mu-m.j/(mu+w)**2)*t
    u,v=m.exp(F),m.exp(-F);up,vp=Fp*u,-Fp*v;uc,vc,upc,vpc=map(m.conj,[u,v,up,vp])
    M=m.matrix([[u,v,mu*u,mu*v],[-vc,uc,-lc*vc,lc*uc],[up,vp,u+mu*up,v+mu*vp],[-vpc,upc,-vc-lc*vpc,uc+lc*upc]])
    d1=m.matrix([mu*mu*u,-lc*lc*vc,2*mu*u+mu*mu*up,-2*lc*vc-lc*lc*vpc]);d2=m.matrix([mu*mu*v,lc*lc*uc,2*mu*v+mu*mu*vp,2*lc*uc+lc*lc*upc])
    c1=-m.lu_solve(M,d1);c2=-m.lu_solve(M,d2);la=-w
    T=m.matrix([[la*la+c1[0]+la*c1[2],c1[1]+la*c1[3]],[c2[0]+la*c2[2],la*la+c2[1]+la*c2[3]]]);K=T*m.diag([1,-1])*T**-1
    return 2*m.j*c1[3],-K[0,1],m.re(K[0,0])

def check(fun,w,inv):
    maxima=[m.mpf(0)]*4
    for xx,tt in [('.13','.017'),('-.27','-.023'),('.31','.041')]:
        x,t=m.mpf(xx),m.mpf(tt);E,p,e=fun(x,t)
        r=[m.diff(lambda z:fun(x,z)[0],t)-m.diff(lambda z:fun(z,t)[0],x,3)-6*abs(E)**2*m.diff(lambda z:fun(z,t)[0],x)-2*p,m.diff(lambda z:fun(z,t)[1],x)-2*E*e-2*m.j*w*p,m.diff(lambda z:fun(z,t)[2],x)+2*m.re(p*m.conj(E)),e*e+abs(p)**2-inv]
        maxima=[max(a,abs(b)) for a,b in zip(maxima,r)]
    assert max(maxima)<m.mpf('1e-35'),maxima
    return [m.nstr(v,9) for v in maxima]
if __name__=='__main__':
    result={}
    for name,fn,w,inv in [('soliton',soliton,m.mpf('1.5'),1),('double_pole',double,m.mpf('1.5'),1),('KM',lambda x,t:cw(x,t,1,'.5'),m.mpf('.5'),2),('AB',lambda x,t:cw(x,t,m.sqrt(3)/2,1),m.mpf('.5'),5),('rogue',lambda x,t:cw(x,t,'.5','.5'),m.mpf('.5'),2)]:
        result[name]=check(fn,w,inv);print(name,result[name],flush=True)
    data={'decimal_precision':45,'sample_points':[['.13','.017'],['-.27','-.023'],['.31','.041']],'residual_order':['Et-Exxx-6|E|^2Ex-2p','px-2Eeta-2i omega p','eta_x+2Re(p E*)','material invariant'],'results':result,'scope':'Finite point independent differentiation; not a general symbolic proof.'}
    Path(__file__).with_name('exact_validation.json').write_text(json.dumps(data,indent=2))
