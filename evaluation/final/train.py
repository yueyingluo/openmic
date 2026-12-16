"""Offline CPU regression. The same grouped holdouts and penalty apply to all methods."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from itertools import combinations


here=Path(__file__).resolve().parents[2]/'artifacts'/'final-evaluation'
out=here/'results'
out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(here/'rows.csv',dtype={'group':str,'id':str,'split':str})
a=np.load(here/'features.npz')
X,S,C=[a[k].astype(float) for k in ('surface','semantic','cues')]
assert len(d)==len(X)==len(S)==len(C)==3210
assert np.isfinite(np.c_[X,S,C]).all() and not d.duplicated(['dataset','id']).any()
Y=d.target.values
def dataset(k):
    return np.where(d.dataset==k)[0]
def fit(idx,test,parts,alpha):
    cols=[]
    for b in parts:
        sd=b[idx].std(0); sd[sd<1e-7]=1.
        cols.append((b-b[idx].mean(0))/sd/np.sqrt(b.shape[1]))
    x=np.column_stack(cols)
    reg=Ridge(alpha=alpha,solver='cholesky').fit(x[idx],Y[idx])
    return reg.predict(x[test]),reg,x

def pairdiff(y,p,g):
    got=[]
    for key in np.unique(g):
        same=np.where(g==key)[0]
        vals=[(1+np.sign((y[i]-y[j])*(p[i]-p[j])))/2 for i,j in combinations(same,2) if y[i]!=y[j]]
        if vals:got.append(np.mean(vals))
    return float(np.mean(got)) if got else None,len(got)

def score(y,p,g,paired):
    mae=float(np.mean(abs(y-p)))
    rho=float(spearmanr(y,p).statistic)
    pw,n=pairdiff(y,p,g) if paired else (None,0)
    return dict(n=len(y),rho=rho,mae=mae,pair=pw,pair_groups=n)
def boot(y,p0,p1,g):
    # Reuse the same held-out predictions. Each resampled group retains all of its items.
    keys=np.unique(g)
    ids=[np.where(g==k)[0] for k in keys]
    rng=np.random.default_rng(42)
    deltas=[]
    for _ in range(3000):
        i=np.concatenate([ids[j] for j in rng.integers(len(ids),size=len(ids))])
        if np.ptp(y[i])==0:continue
        ranks=pd.DataFrame({'y':y[i],'a':p0[i],'b':p1[i]}).rank().to_numpy(copy=True)
        ranks-=ranks.mean(0)
        ranks/=np.linalg.norm(ranks,axis=0)
        deltas.append([(ranks[:,2]-ranks[:,1])@ranks[:,0],(abs(y[i]-p1[i])-abs(y[i]-p0[i])).mean()])
    return np.nanquantile(deltas,[.025,.975],axis=0).T.tolist()
def run(name,idx,tests):
    assist=not np.isnan(d.link.values[idx]).any()
    configs={'surface':[X],'semantic':[X,S],'automatic':[X,S,C]}
    if assist:configs['annotated']=[X,S,d.link.values[:,None]]
    predictions={m:np.full(len(d),np.nan) for m in configs}
    summary={}
    for test in tests:
        train=np.setdiff1d(idx,test)
        assert not set(d.group[train])&set(d.group[test])
        assert not set(d.sha[train])&set(d.sha[test])
        if name=='CMHL':assert set(d.split[train])=={'train','validation'}
        for m,b in configs.items():
            assert np.isnan(predictions[m][test]).all()
            predictions[m][test]=fit(train,test,b,10.)[0]
    held=np.sort(np.concatenate(tests))
    y=Y[held];g=d.group.values[held]
    table=d.iloc[held].copy()
    for m,b in configs.items():
        p=predictions[m][held]
        assert np.isfinite(p).all()
        table[m]=p
        summary[m]=score(y,p,g,name!='CMHL')
        if m in ['automatic','annotated']:
            base=predictions['semantic'][held]
            summary[m]['delta_rho']=summary[m]['rho']-summary['semantic']['rho']
            summary[m]['delta_mae']=summary[m]['mae']-summary['semantic']['mae']
            summary[m]['intervals_rho_mae']=boot(y,base,p,g)
    table.to_csv(out/(name+'-predictions.csv'),index=False)
    print(name,json.dumps(summary,ensure_ascii=False),flush=True)
    return summary
cm=dataset('CMHL'); team=dataset('Team'); ccl=dataset('CCL')
av=team[d.link.iloc[team].notna().to_numpy()]
assert list(map(len,[cm,ccl,team,av]))==[2590,320,300,100]
def hold(i):return [i[(d.split.values[i]==v)] for v in sorted(set(d.split.values[i]))]
def evaluate():
    res={}
    res['CMHL']=run('CMHL',cm,[cm[d.split.values[cm]=='confirmation']])
    res['CCL']=run('CCL',ccl,[ccl[d.split.values[ccl]=='2']])
    res['Team']=run('Team',team,hold(team))
    res['AV']=run('AV',av,hold(av))
    (out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
    # Refit once on all team drafts for exploratory scoring only. No label-derived feature inputs.
    parts=[X,S,C]
    _,model,Z=fit(team,team,parts,10.)
    means=np.concatenate([x[team].mean(0) for x in parts])
    scales=np.concatenate([np.where(x[team].std(0)<1e-7,1.,x[team].std(0))*np.sqrt(x.shape[1]) for x in parts])
    w=model.coef_/scales; intercept=model.intercept_-means@w
    np.savez(out/'team-model.npz',w=w,intercept=intercept)
    assert np.allclose(np.column_stack(parts)[team]@w+intercept,model.predict(Z[team]))
    # Also report a sensitivity check under fixed penalties; these do not select the main model.
    lines=[]
    for k,idx,tests in [('CMHL',cm,[cm[d.split.values[cm]=='confirmation']]),('CCL',ccl,[ccl[d.split.values[ccl]=='2']]),('Team',team,hold(team)),('AV',av,hold(av))]:
        for alpha in [1.,10.,100.]:
            for method,blocks in [('surface',[X]),('semantic',[X,S]),('automatic',[X,S,C]),('annotated',[X,S,d.link.values[:,None]])]:
                if k=='Team' and method=='annotated':continue
                pred=np.concatenate([fit(np.setdiff1d(idx,te),te,blocks,alpha)[0] for te in tests])
                test=np.concatenate(tests)
                lines.append(dict(dataset=k,alpha=alpha,model=method,**score(Y[test],pred,d.group.values[test],k!='CMHL')))
    pd.DataFrame(lines).to_csv(out/'sensitivity.csv',index=False)
if __name__=='__main__':evaluate()
