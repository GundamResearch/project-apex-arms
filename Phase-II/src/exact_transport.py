"""Integer transport and dual witness from independent graph inequalities."""
import numpy as np
import networkx as nx
def integer_margins(p,cuts):
    # Use the exact common power-of-two denominator of the *numerical inputs*.
    # The normal CDF and body thresholds remain numerical approximations.
    raw=[float(v).as_integer_ratio() for v in np.r_[p,cuts]]
    d=max(b for a,b in raw)
    n=[a*(d//b) for a,b in raw]
    p0=n[:len(p)]
    p0[int(np.argmax(p))]+=d-sum(p0)
    q0=[b-a for a,b in zip(n[len(p):],n[len(p)+1:])]
    assert sum(p0)==sum(q0)==d and min(p0)>=0 and min(q0)>0
    return p0,q0,d
def integer_solve(c,p,cuts,sign):
    a,b,d=integer_margins(p,cuts)
    h,w=len(a),len(b)
    m=(c*8*sign).astype(int)
    assert np.array_equal(m,c*8*sign)
    graph=nx.DiGraph()
    graph.add_nodes_from((i,dict(demand=-v)) for i,v in enumerate(a))
    graph.add_nodes_from((h+j,dict(demand=v)) for j,v in enumerate(b))
    graph.add_weighted_edges_from((i,h+j,int(m[i,j])) for i in range(h) for j in range(w))
    total,dic=nx.network_simplex(graph)
    flows=[[dic[i][j+h] for j in range(w)] for i in range(h)]
    assert list(map(sum,flows))==a and list(map(sum,zip(*flows)))==b
    assert all(v>=0 and isinstance(v,int) for row in flows for v in row)
    x=np.array([[v/d for v in row] for row in flows])
    # Bellman–Ford from a virtual zero root. Transport with positive flow has
    # both forward and reverse inequalities. Rows carry negative potentials.
    active=np.array([[v>0 for v in row] for row in flows])
    src,dst=np.where(active)
    s=np.zeros(h,dtype=int);t=np.zeros(w,dtype=int)
    for _ in range(h+w+1):
        prior_s,prior_t=s.copy(),t.copy()
        t=np.minimum(t,(s[:,None]+m).min(0))
        np.minimum.at(s,src,t[dst]-m[src,dst])
        if np.array_equal(prior_s,s) and np.array_equal(prior_t,t):break
    slack=m+s[:,None]-t[None,:]
    assert slack.min()>=0 and (slack[active]==0).all()
    dual=sum(-int(y)*v for y,v in zip(s,a))+sum(int(y)*v for y,v in zip(t,b))
    assert total==dual
    value=sign*total/(d*8)
    err=max(abs(x.sum(0)-np.diff(cuts)).sum(),abs(x.sum(1)-p).sum())
    assert err<3.e-14 and abs((c*x).sum()-value)<1.e-14
    return dict(value=value,primal=value,gap=0.,slack=0.,error=err),dict(x=x,u=-s/8.,v=t/8.,bits=d.bit_length()-1,
        row=src,col=dst,ints=np.array([str(flows[i][j]) for i,j in zip(src,dst)]),total=str(total))
