"""How easy is the released data? Simple classifiers without neural networks, and a look at the recordings."""
import numpy as np
from common import RECORDINGS, REPO, load, pieces, save_json, write_csv
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

print("\n== C. data ==")
raw = {n: load(n) for n in RECORDINGS}
centres = {n: r.mean(0) for n, r in raw.items()}
info = {}
for n, r in raw.items():
    t = np.loadtxt(REPO / "dataset" / n / "timestamp.txt")
    same = int(np.sum(np.all(r[1:] == r[:-1], axis=1)))
    unique = len(np.unique(r, axis=0))
    spread = float(np.sqrt(((r - centres[n]) ** 2).sum(1).mean()))
    nearest = min(float(np.linalg.norm(centres[n] - centres[m])) for m in RECORDINGS if m != n)
    gaps = np.diff(t)
    info[n] = {"rows": len(r), "labels_and_stamps": len(t), "repeats_previous": same, "unique": unique, "spread": spread,
               "nearest_centre": nearest, "sessions": int((gaps > 5).sum() + 1), "span_s": float(t[-1] - t[0])}
    print(f"{n:24s} rows {len(r)}, stamps {len(t)}, equal to previous {same}, unique {unique}, spread {spread:.3f},"
          f" nearest other centre {nearest:.3f}, takes (gap > 5 s) {info[n]['sessions']}, span {info[n]['span_s']:.0f} s")
print("total rows", sum(len(r) for r in raw.values()))

x, y, k = pieces()
mean, flat = x.mean(1), x.reshape(len(x), -1)
models = {
    "nearest centroid": (NearestCentroid, mean),
    "1-NN": (lambda: KNeighborsClassifier(1), flat),
    "logistic regression": (lambda: LogisticRegression(max_iter=5000), mean),
    "LDA (shrinkage)": (lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), mean),
}
n_of = np.bincount(y)
first, last = k < np.floor(0.6 * n_of[y]), k >= np.ceil(0.7 * n_of[y])
rows, result = [], {}
print(f"\n{len(x)} pieces; random split as main.py (90/10, 50 seeds); time split: first 60 % / gap 10 % / last 30 %")
for name, (make, f) in models.items():
    acc = []
    for seed in range(50):
        order = np.random.default_rng(seed).permutation(len(x))
        cut = int(len(x) * 0.9)
        tr, te = order[:cut], order[cut:]
        pred = make().fit(f[tr], y[tr]).predict(f[te])
        acc.append(float((pred == y[te]).mean()))
        rows += [[name, f"random{seed}", RECORDINGS[y[i]], k[i], RECORDINGS[p]] for i, p in zip(te, pred)]
    pred = make().fit(f[first], y[first]).predict(f[last])
    rows += [[name, "time", RECORDINGS[a], b, RECORDINGS[p]] for a, b, p in zip(y[last], k[last], pred)]
    hit = pred == y[last]
    per = {r: float(hit[y[last] == i].mean()) for i, r in enumerate(RECORDINGS)}
    result[name] = {"random_mean": float(np.mean(acc)), "random_min": min(acc), "time": float(hit.mean()), "time_per_recording": per}
    print(f"  {name:20s} random {100 * np.mean(acc):5.1f} % (min {100 * min(acc):.0f})   time {100 * hit.mean():5.1f} % of {len(hit)}   "
          + " ".join(f"{r[:5]} {100 * v:.0f}" for r, v in per.items()))
write_csv("baseline_predictions.csv", ["model", "split", "recording", "piece", "predicted"], rows)
save_json("baselines.json", {"data": info, "models": result})
