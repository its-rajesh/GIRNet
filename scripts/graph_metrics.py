"""Graph-recovery metrics from saved predicted/target adjacency (N,C,C), in dB."""
import json, sys
import numpy as np
def db(a): return 20*np.log10(np.maximum(a, 1e-3))
def metrics(pred, targ):
    n, c, _ = pred.shape; off = ~np.eye(c, dtype=bool)
    p, t = db(pred)[:, off], db(targ)[:, off]
    pc, tc = p - p.mean(1, keepdims=True), t - t.mean(1, keepdims=True)
    r_within = np.mean((pc*tc).sum(1) / np.sqrt((pc**2).sum(1)*(tc**2).sum(1) + 1e-12))
    iu = np.triu_indices(p.shape[1], 1)
    dp, dt = (p[:, :, None]-p[:, None, :])[:, iu[0], iu[1]], (t[:, :, None]-t[:, None, :])[:, iu[0], iu[1]]
    valid = np.abs(dt) > 1e-6
    pair = np.mean((np.sign(dp) == np.sign(dt))[valid])
    strongest = np.mean(p.argmax(1) == t.argmax(1))
    slope = np.polyfit(t.ravel(), p.ravel(), 1)
    return dict(r_within=float(r_within), r_pooled=float(np.corrcoef(p.ravel(), t.ravel())[0, 1]),
                pair_order=float(pair), strongest=float(strongest), mae_db=float(np.abs(p-t).mean()),
                slope=float(slope[0]), intercept_db=float(slope[1]))
if __name__ == "__main__":
    d = sys.argv[1]
    print(json.dumps({k: round(v, 4) for k, v in metrics(np.load(f"{d}/predicted_adjacency.npy"), np.load(f"{d}/target_adjacency.npy")).items()}))
