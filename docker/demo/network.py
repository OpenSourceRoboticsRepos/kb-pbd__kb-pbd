"""Inference with the released grasp_recognition_lstm.h5 on the released recordings."""
from itertools import permutations, product

import h5py
import matplotlib
import numpy as np
import tensorflow as tf
from common import GRASPS, OUT, RECORDINGS, REPO, pieces, save_json, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H5 = str(REPO / "grasp_recognition_lstm" / "grasp_recognition_lstm.h5")


def one_to_one(table):
    """Best naming of the 4 outputs for 4 rows: (correct, outputs per row)."""
    return max((sum(table[i, p[i]] for i in range(4)), p) for p in permutations(range(4)))


def merged(table):
    """Best map of 5 recordings to 4 outputs with every output used (two recordings share one)."""
    maps = (m for m in product(range(4), repeat=5) if len(set(m)) == 4)
    return max((sum(table[i, m[i]] for i in range(5)), m) for m in maps)


def counts(y, out, rows):
    return np.array([[np.sum((y == r) & (out == c)) for c in range(4)] for r in rows])


print("\n== B. released network ==")
model = tf.keras.models.load_model(H5, compile=False)
print("layers:", ", ".join(f"{type(la).__name__}{la.output_shape}" for la in model.layers), "| parameters", model.count_params())
try:
    tf.keras.models.load_model(H5)
    print("load_model as in the Keras manual: works")
except ValueError as err:
    print("load_model without compile=False:", str(err).split(".")[0][:110])

with h5py.File(H5) as h5:
    steps = int(h5["optimizer_weights"]["iter:0"][()])
print("training steps stored in the file:", steps)

x, y, k = pieces()
print("largest |wrist coordinate| in the data:", f"{np.abs(x[:, :, :3]).max():.1e}", "(wrist already subtracted)")
short30, short20 = x.copy(), x.copy()
short30[:, 30:], short20[:, 20:] = 0, 0
variants = {
    "50 frames": x,
    "30 frames + 20 zero": short30,
    "20 frames + 30 zero": short20,
    "x,y,z blocks [3,21]": x.reshape(-1, 50, 21, 3).swapaxes(2, 3).reshape(-1, 50, 63),
    "wrist subtracted": (x.reshape(-1, 50, 21, 3) - x.reshape(-1, 50, 21, 3)[:, :, :1]).reshape(-1, 50, 63),
}
rng = np.random.default_rng(0)
summary, rows, tables = {}, [], {}
for name, data in variants.items():
    prob = model.predict(data, verbose=0)
    out = prob.argmax(1)
    rows += [[name, RECORDINGS[a], b, *(f"{v:.6f}" for v in p)] for a, b, p in zip(y, k, prob)]
    table = counts(y, out, range(5))
    tables[name] = table
    g = y > 0
    best, naming = one_to_one(table[1:])
    best5, map5 = merged(table)
    null = [one_to_one(counts(rng.permutation(y[g]), out[g], range(1, 5)))[0] / g.sum() for _ in range(1000)]
    summary[name] = {
        "table": table.tolist(), "accuracy_4_grasps": best / g.sum(), "naming": naming,
        "accuracy_in_label_order": float(np.trace(table[1:]) / g.sum()),
        "accuracy_two_merged": best5 / len(y), "merged_map": map5,
        "chance_mean": float(np.mean(null)), "chance_95": float(np.quantile(null, 0.95)),
        "mean_top_probability": float(prob.max(1).mean()),
    }
    s = summary[name]
    print(f"\n[{name}] recording x output (pieces), mean top probability {s['mean_top_probability']:.2f}")
    for r, line in zip(RECORDINGS, table):
        print(f"  {r:24s}" + "".join(f"{v:5d}" for v in line))
    print(f"  best naming, 4 grasp types: {100 * s['accuracy_4_grasps']:.1f} %  (pieces shuffled: mean {100 * s['chance_mean']:.1f} %,"
          f" 95 % quantile {100 * s['chance_95']:.1f} %); label order: {100 * s['accuracy_in_label_order']:.1f} %;"
          f" 5 recordings, two merged: {100 * s['accuracy_two_merged']:.1f} %")

# Pieces of one recording are not independent. If each recording simply had one output of its own, drawn at random:
draws = np.array([len(set(d)) / 4 for d in product(range(4), repeat=4)])
summary["recording_level_null"] = {"mean": float(draws.mean()), "p_perfect": float((draws == 1).mean())}
print(f"\nchance if each recording had one fixed random output: mean {100 * draws.mean():.1f} %, all four different {100 * (draws == 1).mean():.1f} %")

# Information, chosen after the first run: leave each of the five recordings out in turn.
late = k >= np.ceil(0.7 * np.bincount(y)[y])
loo = {}
for name in ("50 frames", "30 frames + 20 zero"):
    out = np.array([int(np.argmax([float(v) for v in r[3:]])) for r in rows if r[0] == name])
    print(f"\n[{name}] four of the five recordings, best naming (post hoc)")
    for skip in range(5):
        keep = [i for i in range(5) if i != skip]
        hits, naming = one_to_one(tables[name][keep])
        use = y != skip
        right = np.array([naming[keep.index(a)] == b for a, b in zip(y[use], out[use])])
        end = right[late[use]]
        loo[f"{name} without {RECORDINGS[skip]}"] = {"accuracy": hits / use.sum(), "naming": naming, "last_30": float(end.mean())}
        print(f"  without {RECORDINGS[skip]:23s} {hits:3d}/{use.sum()} = {100 * hits / use.sum():.1f} %, naming {naming},"
              f" last 30 %: {end.sum()}/{len(end)}")
    best = max(v["accuracy"] for n, v in loo.items() if n.startswith(name))
    null = []
    for _ in range(1000):
        t = counts(rng.permutation(y), out, range(5))
        null.append(max(one_to_one(np.delete(t, s, 0))[0] / np.delete(t, s, 0).sum() for s in range(5)))
    print(f"  best {100 * best:.1f} %; pieces shuffled: mean {100 * np.mean(null):.1f} %, max of 1000 {100 * max(null):.1f} %")
    loo[f"{name} shuffled"] = {"mean": float(np.mean(null)), "max": max(null)}
four = np.mean([len(set(d)) == 4 for d in product(range(4), repeat=5)])
print(f"  if each recording had one random output: P(four separated) = {100 * four:.1f} %")
summary["leave_one_out"], summary["steps"] = loo, steps
write_csv("network_outputs.csv", ["input", "recording", "piece", "out0", "out1", "out2", "out3"], rows)
c1 = max(summary[n]["accuracy_4_grasps"] for n in ("50 frames", "30 frames + 20 zero"))
summary["C1"] = {"value": c1, "pass": bool(c1 >= 0.9)}
save_json("network.json", summary)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, name in zip(axes, ("50 frames", "30 frames + 20 zero")):
    share = tables[name] / tables[name].sum(1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(tables[name]):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if share[i, j] > 0.6 else "black")
    ax.set(title=name, xlabel="network output (unnamed)", xticks=range(4), yticks=range(5), yticklabels=RECORDINGS)
fig.suptitle("Released network on the released recordings (number of 50-frame pieces)")
fig.tight_layout()
fig.savefig(OUT / "network_outputs.png", dpi=130)
print("grasp order:", GRASPS)
