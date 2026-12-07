import sys, numpy as np
sys.path.insert(0,"/var/lib/agent/scratch/AT-3717/dm/experiments/11_e5_embedding_ladder_runs")
import analyze as A
from scipy.optimize import nnls
base="/var/lib/agent/scratch/AT-3717/dm/experiments/11_e5_embedding_ladder_runs/raw/"
rows=A.load_runs([base+"phase1",base+"phase2"])
P=A.points(A.cell_table(rows,"const")); vs,gx=A.groups(P["grp"]); y=P["y"]; print(vs)
n=A.n_of(0.0384898994,P["ne"],P["emb"])
E=np.array([0.118111482,0,0.0143918088]); al=0.0745049659; a=4.83443900; b=0.0395446328; be=al+3.999999
pred=E[gx]+a*n**-al+b*n**-be
print("witness RSS",((y-pred)**2).sum())
# refine: for fixed c, alpha, delta(<=4) NNLS
from scipy.optimize import minimize
def r(p):
    c,al,d=p
    n=A.n_of(c,P["ne"],P["emb"]); X=np.zeros((40,5)); X[np.arange(40),gx]=1; X[:,3]=n**-al; X[:,4]=n**-(al+d)
    return nnls(X,y)[1]**2
best=min((minimize(r,x0,method="Nelder-Mead",options=dict(xatol=1e-6,fatol=1e-12,maxiter=4000)) for x0 in [(0.0385,0.0745,4.0),(0.04,0.07,3.0),(0.03,0.1,2.0)]),key=lambda o:o.fun)
print("NM",best.x,best.fun)
