"""Two-state independent posteriors and exact KL differences with fixed prior strength."""
from core import *
import math
def perm(p,switch):
    ix=np.array([1,0] if switch else [0,1])
    return vh.BayesianGaussianHMM(p.initial_alpha[ix],p.transition_alpha[np.ix_(ix,ix)],p.mean[ix],p.beta[ix],p.wishart_scale[ix],p.degrees[ix])
def constant(y,g,M,h,q):
    return float(g[0]@q.expected_log_initial()+(M*q.expected_log_transition()).sum()+
                 (g*q.expected_log_emission(y)).sum()+h)
def build_bank(training,x):
    bank=[]; factors={}; const=[]; j0=l0=0
    for j,n in enumerate(x['lengths']):
        s,i=divmod(j,72);y=training[s][i]
        q0=vh.BayesianGaussianHMM(*(x[k][j] for k in ('alpha','trans','mean','beta','W','df')))
        g=x['gamma'][j0:j0+n];xi=x['xi'][l0:l0+n-1];M=x['M'][j]
        c=constant(y,g,M,x['H'][j],q0)
        const.append(c);post=[]
        for flip in (False,True):
            q=perm(q0,flip);sl=slice(None,None,-1) if flip else slice(None)
            u=g[:,sl];v=xi[:,sl,sl];A=M[sl,sl]
            check(abs(constant(y,u,A,x['H'][j],q)-c)<2e-10,'constant relabelling')
            for a in list(vars(q).values())+[u,v,A]:a.setflags(write=False)
            cnt=u.sum(0)
            stat=vh.HMMSufficientStatistics(u[0],A,cnt,u.T@y,np.einsum('th,td,te->hde',u,y,y),c,1.)
            # These diagnostics use Stage 1 prior concentrations, not the Stage 2 prior.
            post.append(vh.LocalChildFit(q,stat,c,1./1.2,A.sum(1)/(.2+A.sum(1)),cnt/(1+cnt)))
            factors[id(q)]=vh.ForwardBackwardResult(u,v,c)
        bank.append(post);j0+=n;l0+=n-1
    check((j0,l0)==(13920,13632),'lengths')
    return bank,factors,np.array(const).reshape(4,72)
def priors(parents,c):
    return [[vh.child_prior_from_parent(p,c.child_parent_strength,c.min_covar) for p in row] for row in parents]
def flat_alpha(p):
    return np.vstack((p.initial_alpha,p.transition_alpha))
def logbeta(p):
    return sum(sum(math.lgamma(float(v)) for v in a)-math.lgamma(float(a.sum())) for a in flat_alpha(p))
def parts(q,p):
    return [vh._dirichlet_kl(q.initial_alpha,p.initial_alpha)]+[vh._dirichlet_kl(q.transition_alpha[h],p.transition_alpha[h]) for h in (0,1)]+[vh._normal_wishart_kl(q,p,h) for h in (0,1)]
class Costs:
    """Use the official KL to one immutable reference per source. All candidate
    KLs then equal KL(q||ref) + E_q log(ref/p). The beta and df terms that
    do not depend on the parent cancel exactly. No small-variance expansion."""
    def __init__(self,bank,initial):
        self.bank=bank
        self.reference=[row[0].copy() for row in initial]
        self.fixed=[]
        for s,ref in enumerate(self.reference):
            qs=[p.posterior for b in bank[72*s:72*s+72] for p in b]
            d=np.array([vh.kl_divergence(q,ref) for q in qs])
            alpha=np.array([flat_alpha(q) for q in qs])
            elog=vh._digamma(alpha)-vh._digamma(alpha.sum(-1))[...,None]
            E=np.array([q.wishart_scale*q.degrees[:,None,None] for q in qs])
            m=np.array([q.mean for q in qs])
            self.fixed.append((d,elog,E,m))
    def __call__(self,P):
        cost=np.empty((4,72,3,2))
        for s,ref in enumerate(self.reference):
            d,elog,E,m=self.fixed[s]
            for k,p in enumerate(P[s]):
                check(np.array_equal(p.beta,ref.beta) and np.array_equal(p.degrees,ref.degrees),'prior strength')
                da=flat_alpha(p)-flat_alpha(ref)
                dir_shift=logbeta(p)-logbeta(ref)-np.einsum('nij,ij->n',elog,da)
                mats=np.linalg.inv(p.wishart_scale)-np.linalg.inv(ref.wishart_scale)
                det=np.linalg.slogdet(p.wishart_scale)[1]-np.linalg.slogdet(ref.wishart_scale)[1]
                wish_shift=.5*(p.degrees@det+np.einsum('nhij,hji->n',E,mats))
                # Difference of two quadratic forms in the posterior mean.
                mean_shift=.5*np.einsum('h,hi,nhij,nhj->n',p.beta,ref.mean-p.mean,E,2*m-p.mean-ref.mean)
                cost[s,:,k,:]=(d+dir_shift+wish_shift+mean_shift).reshape(72,2)
        check(np.isfinite(cost).all() and cost.min()>=-1e-8,'KL')
        return cost
def compare_objects(a,b):
    for k in vars(a):near(getattr(a,k),getattr(b,k),1e-10)
def untwist_check(bank,training,x):
    for j,(a,b) in enumerate(bank):
        for name,orig in zip(vars(a.posterior),('alpha','trans','mean','beta','W','df')):
            check(np.array_equal(getattr(a.posterior,name),x[orig][j]),'frozen identity')
            check(np.array_equal(getattr(perm(b.posterior,True),name),x[orig][j]),'frozen swap')
        check(np.array_equal(b.statistics.transitions[::-1,::-1],a.statistics.transitions),'stat swap')
    return vi._hash_array_collection([a.posterior for a,b in bank])
