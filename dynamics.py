"""Conditional spin dynamics for a validated 3D geometry.

One time step is one token. The feature stored at t+1 drives t -> t+1.
Each validation/test sequence contributes one forecast from a two-state warm
start. The teacher supplies token features, never subsequent state updates.
A good forecast here does not establish self-contained language generation.
"""
import numpy as np


def _velocity(left, right):
    dot = (left * right).sum(axis=-1, keepdims=True)
    if np.min(dot) <= -1.0 + 1e-9:
        raise ValueError("antipodal_step")
    return 2. * (right - dot * left) / (1. + dot)


def _fit_gilbert(m, u, lag):
    """Fit J, A, K, B by unconstrained least squares, as in the README.

    m has shape [sequences, steps, sites, 3]. Compute both velocities within
    sequences before flattening. Chunked QR avoids a trace-sized design.
    """
    n = m.shape[2]
    d = 3*n
    v = _velocity(m[:, :-1], m[:, 1:])
    current = m[:, 1:-1].reshape(-1, d)
    v_new = v[:, 1:].reshape(-1, d)
    v_old = v[:, :-1].reshape(-1, d)
    tokens = u[:, 2:].reshape(-1, u.shape[-1])
    J, A, K = np.zeros((3, d, d))
    B = np.empty((d, u.shape[-1]))
    condition = []
    for i in range(n):
        sl = slice(3*i, 3*i+3)
        idx = np.delete(np.arange(d), sl)
        reduced = None
        for start in range(0, len(current), 2048):
            part = slice(start, start+2048)
            features = [-current[part][:, idx], v_new[part]]
            if lag:
                features.append(v_old[part])
            x = np.column_stack([*features, -tokens[part]])
            cross = np.cross(current[part, sl][:, None, :], np.eye(3)).transpose(0,2,1)
            design = (cross[..., None]*x[:, None, None, :]).reshape(-1, 3*x.shape[1])
            system = np.column_stack((design, v_new[part, sl].ravel()))
            if reduced is not None:
                system = np.vstack((reduced, system))
            reduced = np.linalg.qr(system, mode="r")
        theta, _, rank, singular = np.linalg.lstsq(
            reduced[:, :-1], reduced[:, -1], rcond=1e-10)
        if rank < len(theta):
            raise ValueError("rank_deficient")
        condition.append(float(singular[0] / singular[-1]))
        coeffs = theta.reshape(3, -1)
        J[sl, idx] = coeffs[:, :d-3]
        A[sl] = coeffs[:, d-3:2*d-3]
        if lag:
            K[sl] = coeffs[:, 2*d-3:3*d-3]
        B[sl] = coeffs[:, -u.shape[-1]:]
    return (J,A,K,B), max(condition)


def _step(m, u, previous_v, law):
    """Solve (I - C(m) A) v = C(m) (-J m - B u + K previous_v)."""
    J, A, K, B = law
    batch, n, _ = m.shape
    d = 3*n
    h = -m.reshape(batch,d) @ J.T - u @ B.T + previous_v.reshape(batch,d) @ K.T
    rhs = np.cross(m, h.reshape(m.shape)).reshape(batch,d,1)
    ca = np.cross(m[:,:,None,:], A.reshape(n,3,d).transpose(0,2,1))
    ca = ca.transpose(0,1,3,2).reshape(batch,d,d)
    v = np.linalg.solve(np.eye(d)-ca, rhs).reshape(m.shape)
    w = (v*v).sum(axis=-1, keepdims=True) / 4.
    return ((1.-w)*m + v) / (1.+w), v


def _baseline_features(state, previous, token):
    return np.column_stack((state, previous, token, np.ones(len(token))))


def _fit_baseline(m, u, tanh):
    d = 3*m.shape[2]
    x = _baseline_features(m[:,1:-1].reshape(-1,d), m[:,:-2].reshape(-1,d),
                           u[:,2:].reshape(-1,u.shape[-1]))
    target = m[:,2:].reshape(-1,d)
    # Inverse-link least squares. The linear baseline remains unconstrained.
    if tanh:
        target = np.arctanh(np.clip(target,-1.+1e-6,1.-1e-6))
    coef, _, rank, singular = np.linalg.lstsq(x, target, rcond=1e-10)
    if rank < x.shape[1]:
        raise ValueError("rank_deficient")
    return coef, float(singular[0] / singular[-1])


def _diagnostics(law):
    J, A, K, B = law
    n = len(J)//3

    def strengths(matrix):
        # Magnitudes remain invariant under sitewise rotations/reflections.
        blocks = matrix.reshape(n,3,n,3)
        return (np.linalg.norm(blocks, axis=(1,3)) / np.sqrt(3.)).tolist()

    a, k = np.linalg.norm(A), np.linalg.norm(K)
    return {
        "exchange": strengths(J),
        "damping": strengths(A),
        "memory_lag1": strengths(K),
        "input_frobenius": float(np.linalg.norm(B)),
        "velocity_norm_fraction": {
            "lag0": float(a/(a+k)) if a+k else None,
            "lag1": float(k/(a+k)) if a+k else None,
        },
    }


def _forecasts(initial, u, horizons, model, coef):
    """Only initial[:, :2] and token inputs are present during prediction."""
    last, now = initial[:,0], initial[:,1]
    gilbert = model.startswith("gilbert")
    velocity = _velocity(last, now) if gilbert else None
    for h in range(1, max(horizons)+1):
        token = u[:,h+1]
        if gilbert:
            nxt, velocity = _step(now, token, velocity, coef)
        elif model == "persistence":
            nxt = now
        else:
            features = _baseline_features(now.reshape(len(now),-1),
                                          last.reshape(len(last),-1), token)
            nxt = (features @ coef).reshape(now.shape)
            if model == "tanh":
                nxt = np.tanh(nxt)
        if not np.isfinite(nxt).all():
            raise FloatingPointError
        last, now = now, nxt
        if h in horizons:
            yield h, now


def _evaluate(m, u, horizons, model, coef, status):
    results = {}
    reachable = []
    for h in horizons:
        reason = "unreachable" if h > m.shape[1]-2 else "empty_split" if not len(m) else status
        results[str(h)] = {"status": reason, "rms": None, "direction_rms": None}
        if reason == "ok":
            reachable.append(h)
    if not reachable:
        return results
    # Failed rollouts are flagged, never removed from the error average.
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for h, pred in _forecasts(m[:,:2], u, reachable, model, coef):
                target = m[:,h+1]
                lengths = np.linalg.norm(pred, axis=-1, keepdims=True)
                def rms(p):
                    return float(np.mean(np.sum((p-target)**2, axis=-1))**.5)
                results[str(h)] = {
                    "status": "ok",
                    "rms": rms(pred),
                    "direction_rms": rms(pred/lengths) if lengths.min()>1e-12 else None,
                }
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
        for h in reachable:
            if results[str(h)]["rms"] is None:
                results[str(h)]["status"] = str(err) if isinstance(err, ValueError) else "unstable"
    return results


def compare_rollouts(spins, inputs, splits, horizons=(1,8,32,128,512)):
    """Fit train sequences and report held-out RMS endpoint errors.

    spins: [batch, T, sites, 3] affine site estimates before normalization.
    inputs: [batch, T, token_feature_dim]. splits: train/val/test per sequence.
    Each endpoint compares against the unit-length observed spin at index 1+h.
    Linear and tanh autoregressors use two states plus token and bias. They
    evolve without normalization. direction_rms normalizes endpoints only.
    Gilbert block strengths are Frobenius norms divided by sqrt(3). The
    fractions compare ||A|| and ||K||, not causal contribution or timescale.
    """
    m, u, splits = np.asarray(spins, float), np.asarray(inputs, float), np.asarray(splits)
    horizons = sorted(set(map(int, horizons)))
    if m.ndim != 4 or m.shape[-1] != 3 or m.shape[1] < 3 or not m.shape[2]:
        raise ValueError("Expected spins with shape [batch, T>=3, sites, 3]")
    if u.ndim != 3 or u.shape[:2] != m.shape[:2] or not u.shape[2]:
        raise ValueError("Expected token features aligned with spins")
    if splits.shape != (len(m),) or not np.isin(splits, ["train","val","test"]).all():
        raise ValueError("Expected train/val/test label per sequence")
    train = splits == "train"
    if not train.any() or not horizons or horizons[0] <= 0:
        raise ValueError("Need train sequences and positive horizons")
    radii = np.linalg.norm(m, axis=-1, keepdims=True)
    if np.min(radii) <= 1e-12 or not np.isfinite(radii).all() or not np.isfinite(u).all():
        raise ValueError("Need nonzero finite spins and finite token features")
    m = m/radii
    d, p = 3*m.shape[2], u.shape[-1]
    counts = {
        "gilbert_lag1": d*(3*d-3+p),
        "gilbert": d*(2*d-3+p),
        "linear": d*(2*d+p+1),
        "tanh": d*(2*d+p+1),
        "persistence": 0,
    }
    output = {
        "protocol": "two observed states, replayed token features, no state correction",
        "max_horizon": m.shape[1]-2,
        "sequences": {key:int((splits==key).sum()) for key in ["train","val","test"]},
        "train_transitions": int(train.sum()*(m.shape[1]-2)),
        "models": {},
    }
    for model, count in counts.items():
        row = {"parameters": count, "status": "ok", "condition": None}
        coef = None
        try:
            if model.startswith("gilbert"):
                coef, row["condition"] = _fit_gilbert(m[train], u[train], model=="gilbert_lag1")
                row["interaction_norms"] = _diagnostics(coef)
            elif model != "persistence":
                coef, row["condition"] = _fit_baseline(m[train], u[train], model=="tanh")
        except ValueError as err:
            row["status"] = str(err)
        except np.linalg.LinAlgError:
            row["status"] = "fit_failed"
        for key in ("val","test"):
            idx = splits == key
            row[key] = _evaluate(m[idx], u[idx], horizons, model, coef, row["status"])
        output["models"][model] = row
    return output
