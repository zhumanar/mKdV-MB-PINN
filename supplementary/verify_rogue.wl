Clear[x,t,xi,h,e,p,eta];
xi=x-17t/2; h=1+xi^2+64t^2;
e=(2(1+8I t)/h-1/2)Exp[I(2x-9t)];
p=Exp[I(2x-9t)]*((32t(h-1)-4xi)/h^2+I*(1-(2h+256t^2+32t xi)/h^2));
eta=1+2(xi^2-64t^2-1+16t xi)/h^2;
FullSimplify[{
 D[e,t]-D[e,{x,3}]-6ComplexExpand[e Conjugate[e]]D[e,x]-2p,
 D[p,x]-I p-2e eta,
 D[eta,x]+ComplexExpand[p Conjugate[e]+Conjugate[p]e],
 eta^2+ComplexExpand[p Conjugate[p]]-2
},Assumptions->Element[{x,t},Reals]]
(* Verified result: {0,0,0,0}. *)
