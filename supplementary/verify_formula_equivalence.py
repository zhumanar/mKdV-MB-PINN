"""Check the closed optical/material formulas against independent matrix outputs."""
from pathlib import Path
import json
import numpy as np
from exact_fields import cw_fields,double_pole,rogue_explicit
rng=np.random.default_rng(42);x=rng.uniform(-1,1,101);t=rng.uniform(-.1,.1,101)
mu=.5+1j;w=1.5;W=-1j*mu*x+(4j*mu**3+1j/(mu+w))*t;Wp=-1j*x+(12j*mu**2-1j/(mu+w)**2)*t
z=2*W.real;th=2*W.imag;R,J=Wp.real,Wp.imag
Eclosed=4*np.exp(1j*th)*((1+2j*R)*np.cosh(z)+2*J*np.sinh(z))/(np.cosh(z)**2+4*(R*R+J*J))
E,p,e=cw_fields(x,t,beta=.5);X=x-8.5*t;H=1+X*X+64*t*t
pclosed=np.exp(1j*(2*x-9*t))*((32*t*(H-1)-4*X)/H**2+1j*(1-(2*H+256*t*t+32*t*X)/H**2))
eclosed=1+2*(X*X-64*t*t-1+16*t*X)/H**2
res={'double_pole_E_max_error':float(np.max(abs(Eclosed-double_pole(x,t)[0]))),'rogue_E_max_error':float(np.max(abs(E-rogue_explicit(x,t)))),'rogue_p_max_error':float(np.max(abs(p-pclosed))),'rogue_eta_max_error':float(np.max(abs(e-eclosed)))}
assert max(res.values())<1e-11
Path(__file__).with_name('formula_equivalence.json').write_text(json.dumps(res,indent=2));print(res)
