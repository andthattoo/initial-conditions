"""One synthetic closed-loop trajectory. Python + NumPy.
Tests a sufficient case: logits reveal the retained linear span, recorded
states are noiseless affine mixtures, and the teacher follows our discrete
Gilbert law. The extraction functions do not receive the teacher weights.
Run with python spin_recovery.py for the worked example. Append --sweep for
ten additional runs with independently sampled parameters, tokens and noise.
Each recovery uses a single autoregressive sequence. The vocabulary features
are given. The three vector components per site and equation family are
assumptions. Only training data are used to choose the coordinate system.
"""
import numpy as np

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def cross_matrix(m):
    # C w is the cross product m x w, separately for each site.
    n = len(m)
    c = np.zeros((3*n, 3*n))
    for i, (x, y, z) in enumerate(m):
        c[3*i:3*i+3, 3*i:3*i+3] = [[0,-z,y],[z,0,-x],[-y,x,0]]
    return c

def step(m, u, last_v, law):
    J, A, K, B = law
    c = cross_matrix(m)
    rhs = c @ (-J @ m.ravel() - B @ u + K @ last_v.ravel())
    v = np.linalg.solve(np.eye(m.size) - c @ A, rhs).reshape(m.shape)
    q = (v*v).sum(-1, keepdims=True)/4
    return ((1-q)*m + v)/(1+q), v

def softmax(x):
    p = np.exp(x - x.max(axis=-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def simulate(nsteps=3200,seed=42):
    rng = np.random.default_rng(seed)
    n, vocab, width = 3, 16, 5
    J = np.kron([[0,.075,0],[.075,0,.11],[0,.11,0]], np.eye(3))
    L = np.array([[1,-1,0],[-1,2,-1],[0,-1,1.]])
    A = np.kron(.095*np.eye(n)+.021*L, np.eye(3))
    K = np.kron(np.diag([.016,.028,.021]), np.eye(3))
    B = .126*rng.normal(size=(3*n,width))
    law = J,A,K,B
    emb = rng.normal(size=(vocab,width))
    W = .36*rng.normal(size=(vocab,3*n))
    m, v = unit(rng.normal(size=(n,3))), np.zeros((n,3))
    nuisance = np.zeros(width)
    mixing = np.linalg.qr(rng.normal(size=(14,14)))[0] @ np.diag(np.linspace(.7,1.8,14))
    offset = rng.normal(size=14)
    rows = []
    # Store only for paired evaluation of fresh predictions with shared draws.
    draws = rng.random(nsteps)
    for _ in range(nsteps):
        p = softmax(W @ m.ravel())
        a = np.searchsorted(np.cumsum(p),draws[len(rows)])
        u = emb[a]
        x = mixing @ np.r_[m.ravel(),nuisance] + offset
        rows.append((x,p,u,m))
        m, v = step(m,u,v,law)
        nuisance = .73*nuisance + .94*u
    return [np.stack(s) for s in zip(*rows)],law,emb,draws

def select_coordinates(x,p,train):
    # Zero-horizon case. Log odds expose the 9-dimensional spin span here.
    X = x-x[:train].mean(axis=0)
    y = np.log(p[:train,:-1]/p[:train,-1:])
    y -= y.mean(axis=0)
    C = X[:train].T @ X[:train]/train
    e,U = np.linalg.eigh(C)
    Z = X @ (U / np.sqrt(e))
    Q,s,_ = np.linalg.svd(Z[:train].T @ y/train,full_matrices=False)
    r = np.sum(s>s[0]*1.e-9)
    return Z @ Q[:,:r],s

def unmix(z,train,approximate=False,pencils=64):
    # Nullspace of all degree <= 2 polynomial features, including affine terms.
    rng = np.random.default_rng(69)
    t = z[:train]
    d = t.shape[1]
    i,j = np.triu_indices(d)
    f = np.column_stack([t[:,i]*t[:,j],t,np.ones(train)])
    _,s,Vh = np.linalg.svd(f, full_matrices=False)
    # An exploratory singular gap heuristic only for the noise stress test.
    if approximate:
        split = 1+np.argmax(s[:-1]/s[1:])
        null = Vh[split:]
    else:
        null = Vh[s<s[0]*1.e-9]
    n = len(null)
    if n*3!=d or n==0:
        raise ValueError("No exact full spin decomposition for this test")
    H = np.zeros((n,d,d))
    H[:,i,j] = null[:,:len(i)]/2
    H += H.transpose(0,2,1).copy()
    ell = null[:,len(i):-1]
    # Pick a positive definite combination by search (small toy only).
    co = rng.normal(size=(1024,n))
    combo = np.einsum("ni,ijk->njk",co,H)
    eig = np.linalg.eigvalsh(combo)
    score = eig[:,0]/np.maximum(abs(eig[:,0]),abs(eig[:,-1]))
    idx = score.argmax()
    assert score[idx]>1.e-5
    S = combo[idx]
    center = -.5*np.linalg.solve(S,co[idx] @ ell)
    w,P = np.linalg.eigh(S)
    R = (P/np.sqrt(w))@P.T
    # Near-coincident eigenvalue triples make a single random T fragile.
    # Choose T by training spectral separation alone, never using truth.
    best = -np.inf
    for _ in range(pencils):
        T = np.einsum("i,ijk->jk",rng.normal(size=n),H)
        values,vectors = np.linalg.eigh(R@T@R)
        groups = values.reshape(-1,3)
        between = (groups[1:,0]-groups[:-1,-1]).min() if n>1 else 1.
        score = between / (np.ptp(values)+1.e-14)
        if score>best:
            best,lam,U = score,values,vectors
    # Transformed spin observations, up to scale, orientation, permutation.
    spins = ((z-center)@S@R@U).reshape(len(z),n,3)
    radii = np.linalg.norm(spins[:train],axis=-1)
    return spins/radii.mean(axis=0)[None,:,None], lam, s, radii.std(axis=0)

def velocity(m):
    c = np.sum(m[1:]*m[:-1],axis=2,keepdims=True)
    if np.min(c)<-1+1.e-9:
        raise ValueError("Antipodal step")
    return 2*(m[1:]-c*m[:-1])/(1+c)

def fit(m,u,train,lag=True):
    n = m.shape[1]
    d = 3*n
    v = velocity(m[:train]).reshape(train-1,d)
    J,A,K = np.zeros((3,d,d))
    B = np.zeros((d,u.shape[1]))
    rms, cond = [],[]
    for i in range(n):
        sl = slice(3*i,3*i+3)
        idx = np.delete(np.arange(d),np.arange(3*i,3*i+3))
        # No self field. Current damping and delayed velocity are separate.
        feats = [-m[1:train-1].reshape(train-2,d)[:,idx],v[1:]]
        if lag:
            feats.append(v[:-1])
        feats.append(-u[1:train-1])
        x = np.column_stack(feats)
        C = np.cross(m[1:train-1,i,None,:],np.eye(3)).transpose(0,2,1)
        D = (C[:,:,:,None]*x[:,None,None,:]).reshape(-1,3*x.shape[1])
        y = v[1:,sl].ravel()
        theta,_,rank,s = np.linalg.lstsq(D,y,rcond=None)
        if rank!=D.shape[1]:
            raise ValueError("Insufficient independent observations")
        rms.append(np.mean((D@theta-y)**2)**.5)
        cond.append(s[0]/s[-1])
        coef = theta.reshape(3,-1)
        J[sl,idx] = coef[:,:d-3]
        A[sl] = coef[:,d-3:2*d-3]
        if lag:
            K[sl] = coef[:,2*d-3:3*d-3]
        B[sl] = coef[:,-u.shape[1]:]
    return (J,A,K,B),max(rms),max(cond)

def evaluate(m,u,train,law,steps=32):
    # Initial state at each block comes from observations. Token inputs are
    # replayed. Between block starts there is no teacher state correction.
    vs = velocity(m)
    errors = []
    for t in range(train,len(m)-steps,steps):
        mt,vt = m[t],vs[t-1]
        for j in range(steps):
            mt,vt = step(mt,u[t+j],vt,law)
        errors.append(np.linalg.norm(mt-m[t+steps],axis=1))
    return np.sqrt(np.mean(np.square(errors))),len(errors)

def generate(m,p,emb,draws,train,law,steps=128):
    logodds = np.log(p[:train,:-1]/p[:train,-1:])
    W = np.linalg.lstsq(np.c_[m[:train].reshape(train,-1),np.ones(train)],logodds,rcond=None)[0]
    mt,vt = m[train],velocity(m[train-1:train+1])[0]
    predictions = []
    for r in draws[train:train+steps]:
        prob = softmax(np.r_[np.r_[mt.ravel(),1.] @ W,0.])
        a = np.searchsorted(np.cumsum(prob),r)
        predictions.append(prob)
        mt,vt = step(mt,emb[a],vt,law)
    def samples(probs):
        return (np.cumsum(probs,axis=1)<draws[train:train+steps,None]).sum(axis=1)
    ref = p[train:train+steps]
    same = samples(ref)==samples(predictions)
    return int(np.cumprod(same).sum()),float(np.mean(np.abs(ref-np.array(predictions)).sum(axis=1)/2))

def main(noise=0.,pencils=64,seed=42):
    (x,p,u,truth),true_law,emb,draws = simulate(seed=seed)
    train=2400
    print("Noise relative to each channel:",noise,"candidate pencils:",pencils)
    x += noise*x[:train].std(axis=0)*np.random.default_rng(66+seed).normal(size=x.shape)
    z,s = select_coordinates(x,p,train)
    print("Observed dimensions:",x.shape[1],"retained:",z.shape[1])
    m,lam,sv,rdev = unmix(z,train,approximate=noise>0,pencils=pencils)
    m = unit(m)
    n = m.shape[1]
    print("Candidate spin count:",n,"last singular values:",sv[-n-1:])
    print("Generalized eigenvalues:",lam)
    print("Max training std of recovered radii:",max(rdev))
    # A left-handed site frame flips the sign of its scalar self-damping.
    # Choose the handedness consistent with positive local damping.
    pre,_,_ = fit(m,u,train)
    signs = np.sign(np.diag(pre[1]).reshape(n,3).sum(1))
    m *= signs[None,:,None]
    law,rms,cond = fit(m,u,train)
    no_lag,_,_ = fit(m,u,train,False)
    print("Max training residual RMS and design condition:",rms,cond)
    with_lag = evaluate(m,u,train,law)
    without_lag = evaluate(m,u,train,no_lag)
    autonomous = generate(m,p,emb,draws,train,law)
    print("32-step RMS site error and block count, with delay:",float(with_lag[0]),with_lag[1])
    print("32-step RMS site error and block count, no delay:",float(without_lag[0]),without_lag[1])
    print("Autonomous rollout with shared draws (common prefix out of 128, mean TV along paths):",autonomous)
    print("Recovered exchange strengths (block Frobenius norm/sqrt(3)):")
    print(np.linalg.norm(law[0].reshape(n,3,n,3),axis=(1,3))/np.sqrt(3))
    # Only for evaluation. Estimate the coordinate gauge on the training set
    # so the generating and recovered coefficients can be compared.
    P,_,Vh = np.linalg.svd(m[:train].reshape(train,-1).T @ truth[:train].reshape(train,-1))
    O = P @ Vh
    errors = [np.linalg.norm(est-(O@raw if i==3 else O@raw@O.T))/np.linalg.norm(raw)
              for i,(est,raw) in enumerate(zip(law,true_law))]
    print("Relative parameter errors after frame alignment (J, A, K, B):",np.array(errors))
    if noise==0:
        assert max(errors)<1.e-7 and with_lag[0]<1.e-7 and autonomous[0]==128
    return [*errors, with_lag[0], without_lag[0], *autonomous]

def sweep():
    import contextlib, io
    print("Each row: seed, relative errors J A K B, 32-step RMS with / without lag, shared prefix, mean TV")
    for noise in (0.,.01):
        print("Noise:",noise)
        runs = []
        for seed in range(10):
            with contextlib.redirect_stdout(io.StringIO()):
                row = main(noise=noise,seed=seed)
            runs.append(row)
            print(seed, " ".join(f"{e:.5g}" for e in row))
        print("Medians:",np.median(runs,axis=0))

if __name__=="__main__":
    import sys
    if "--sweep" in sys.argv:
        sweep()
    else:
        main()
        main(noise=.01,pencils=1)
        main(noise=.01)
