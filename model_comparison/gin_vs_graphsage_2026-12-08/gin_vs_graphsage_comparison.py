"""GraphSAGE vs Siamese GIN: official scores, bootstrap CIs, degree breakdown and figure.

Place this file in AICap/model_comparison/gin_vs_graphsage_2026-12-08/ and run it from anywhere:
    ddi-gnn/.venv/Scripts/python.exe model_comparison/gin_vs_graphsage_2026-12-08/gin_vs_graphsage_comparison.py

Inputs (read only): shared/evaluate.py and shared/data/, predictions/graphsage_seed0.csv,
predictions/baseline_*_seed{0,1}.csv, gin_simgnn/Cluster_seed0-1/artifacts/siamese_gin_seed{0,1}/gin_simgnn_seed{k}.csv.
Writes tables/*.csv and gin_vs_graphsage_comparison.png next to this script.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
MC = HERE.parent                                   # model_comparison/
sys.path.insert(0, str(MC / "shared"))
import evaluate as ev                              # noqa: E402

GIN = MC.parent / "models" / "siamese_gin" / "artifacts"
PRED = {("graphsage", 0): MC / "predictions/graphsage_seed0.csv",
        ("gin", 0): GIN / "siamese_gin_seed0/gin_simgnn_seed0.csv",
        ("gin", 1): GIN / "siamese_gin_seed1/gin_simgnn_seed1.csv",
        ("baseline_popularity", 0): MC / "predictions/baseline_popularity_seed0.csv",
        ("baseline_popularity", 1): MC / "predictions/baseline_popularity_seed1.csv",
        ("baseline_prior", 0): MC / "predictions/baseline_prior_seed0.csv",
        ("baseline_prior", 1): MC / "predictions/baseline_prior_seed1.csv"}
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
classes = ev.load_classes()
RES, ALIGNED = {}, {}
for (m, s), f in PRED.items():
    pred, split = pd.read_csv(f), ev.load_split(s)
    RES[(m, s)] = ev.evaluate(pred, split, classes)
    ALIGNED[(m, s)] = ev.check_and_align(pred, split, classes)

# ---- headline table and per-class Task B
rows = []
for (m, s), r in RES.items():
    a, b, c = r["task_a"]["test"], r["task_b"], r["task_c"]
    rows.append(dict(model=m, seed=s, A_auroc=a["auroc"], A_auprc=a["auprc"], A_f1=a["f1"], A_prec=a["precision"],
                     A_rec=a["recall"], A_acc=a["accuracy"], A_thr=a["threshold"], B_macroF1=b["macro_f1"],
                     B_microF1=b["micro_f1"], B_macroAUPRC=b["macro_auprc"], B_macroAUROC=b["macro_auroc"],
                     B_exact=b["exact_match_accuracy"], B_hamming=b["hamming_accuracy"], C_macroAUPRC=c["macro_auprc"],
                     C_macroAUROC=c["macro_auroc"], C_macroF1=c["macro_f1"],
                     val_A_auroc=r["task_a"]["val"]["auroc"], val_A_auprc=r["task_a"]["val"]["auprc"]))
pd.DataFrame(rows).to_csv(OUT / "headline_metrics_by_model_seed.csv", index=False, float_format="%.5f")
PC = pd.DataFrame([dict(model=m, seed=s, cls=x["class"], n_pos=x["n_positive"], F1=x["f1"], prec=x["precision"],
                        rec=x["recall"], AUPRC=x["auprc"], AUROC=x["auroc"], thr=x["threshold"])
                   for (m, s), r in RES.items() for x in r["task_b"]["per_class"]])
PC.to_csv(OUT / "taskB_per_class.csv", index=False, float_format="%.5f")


# ---- paired bootstrap over test pairs (val thresholds held fixed)
def test_rows(m, s):
    d = ALIGNED[(m, s)]
    return d[d.split == "test"].sort_values(["u", "v"]).reset_index(drop=True)


def macro_f1(Y, S, thr):
    f = []
    for k in range(7):
        p = S[:, k] >= thr[k]
        tp, fp, fn = (p & (Y[:, k] == 1)).sum(), (p & (Y[:, k] == 0)).sum(), (~p & (Y[:, k] == 1)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return np.mean(f)


rng, B = np.random.default_rng(0), 2000


def boot(models, seed):
    T = {m: test_rows(m, seed) for m in models}
    y = T[models[0]].label.values
    real = np.where(y == 1)[0]
    Y = T[models[0]][ev.CLASS_COLS].values
    P = [f"p_c{k}" for k in range(7)]
    out = {m: {"auroc": [], "auprc": [], "mf1": []} for m in models}
    for _ in range(B):
        i, j = rng.integers(0, len(y), len(y)), rng.choice(real, len(real))
        for m in models:
            s = T[m].p_int.values
            thr = [x["threshold"] for x in RES[(m, seed)]["task_b"]["per_class"]]
            out[m]["auroc"].append(roc_auc_score(y[i], s[i]))
            out[m]["auprc"].append(average_precision_score(y[i], s[i]))
            out[m]["mf1"].append(macro_f1(Y[j], T[m][P].values[j], thr))
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


BS = {0: boot(["graphsage", "gin", "baseline_popularity"], 0), 1: boot(["gin", "baseline_popularity"], 1)}
ci_rows, diff_rows = [], []
for seed, bs in BS.items():
    for m in bs:
        for k in ["auroc", "auprc", "mf1"]:
            point = RES[(m, seed)]["task_b"]["macro_f1"] if k == "mf1" else RES[(m, seed)]["task_a"]["test"][k]
            ci_rows.append(dict(seed=seed, model=m, metric=k, point=point,
                                lo=np.percentile(bs[m][k], 2.5), hi=np.percentile(bs[m][k], 97.5)))
comparisons = {0: [("graphsage", "gin"), ("gin", "baseline_popularity"), ("graphsage", "baseline_popularity")],
               1: [("gin", "baseline_popularity")]}
for seed, pairs in comparisons.items():
    for a, b in pairs:
        for k in ["auroc", "auprc", "mf1"]:
            d = BS[seed][a][k] - BS[seed][b][k]
            diff_rows.append(dict(seed=seed, comparison=f"{a} - {b}", metric=k, mean_diff=d.mean(),
                                  lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), share_gt0=(d > 0).mean()))
CI = pd.DataFrame(ci_rows)
CI.to_csv(OUT / "bootstrap_ci.csv", index=False, float_format="%.5f")
pd.DataFrame(diff_rows).to_csv(OUT / "bootstrap_paired_differences.csv", index=False, float_format="%.5f")

# ---- AUROC by training degree (seed 0)
sp0 = pd.read_csv(ev.DATA / "pairsplit2_seed0.csv")
deg = np.bincount(sp0[(sp0.split == "train") & (sp0.label == 1)][["u", "v"]].values.ravel(), minlength=1211)
Tg, Tn, Tp = test_rows("graphsage", 0), test_rows("gin", 0), test_rows("baseline_popularity", 0)
y = Tg.label.values
mindeg = np.minimum(deg[Tg.u.values], deg[Tg.v.values])
ds = []
for lo, hi, lab in [(-1, 2, "0–2"), (2, 10, "3–10"), (10, 30, "11–30"), (30, 10**6, ">30")]:
    m = (mindeg > lo) & (mindeg <= hi)
    ds.append(dict(min_train_degree=lab, n=int(m.sum()), n_real=int(y[m].sum()),
                   AUROC_graphsage=roc_auc_score(y[m], Tg.p_int.values[m]),
                   AUROC_gin=roc_auc_score(y[m], Tn.p_int.values[m]),
                   AUROC_popularity=roc_auc_score(y[m], Tp.p_int.values[m])))
DS = pd.DataFrame(ds)
DS.to_csv(OUT / "taskA_auroc_by_min_train_degree_seed0.csv", index=False, float_format="%.5f")
degprod = deg[Tg.u.values] * deg[Tg.v.values]
print("Spearman p_int vs degree product: GraphSAGE %.3f, GIN %.3f; GIN vs GraphSAGE %.3f" % (
    spearmanr(Tg.p_int, degprod).statistic, spearmanr(Tn.p_int, degprod).statistic,
    spearmanr(Tg.p_int, Tn.p_int).statistic))

# ---- figure (plain matplotlib)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
COL = {"graphsage": "#1f5fa8", "gin": "#d9822b", "baseline_popularity": "#8c8c8c"}
NAME = {"graphsage": "GraphSAGE", "gin": "Siamese GIN", "baseline_popularity": "Popularity baseline"}
TICK = {"graphsage": "SAGE", "gin": "GIN", "baseline_popularity": "Popul."}
fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.4))
entries = [("graphsage", 0), ("gin", 0), ("gin", 1), ("baseline_popularity", 0), ("baseline_popularity", 1)]
for ax, (metrics, title) in zip(axes[0], [(["auroc", "auprc"], "Interaction: GraphSAGE leads"),
                                          (["mf1"], "Types: GIN below popularity")]):
    for i, (m, s) in enumerate(entries):
        for j, met in enumerate(metrics):
            r = CI[(CI.model == m) & (CI.seed == s) & (CI.metric == met)].iloc[0]
            x = i + (j - (len(metrics) - 1) / 2) * 0.28
            ax.errorbar(x, r.point, yerr=[[r.point - r.lo], [r.hi - r.point]], fmt="s" if met == "auprc" else "o",
                        mfc="white" if met == "auprc" else COL[m], mec=COL[m], ecolor=COL[m], ms=5, lw=1.2)
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels([f"{TICK[m]}\nseed {s}" for m, s in entries])
    ax.set_title(title)
    ax.margins(x=0.08)
    if len(metrics) == 2:
        ax.axhline(0.5, color="0.75", lw=0.8, ls=":")
        ax.set_ylabel("Test score (Task A)")
        ax.plot([], [], "o", color="0.3", label="AUROC")
        ax.plot([], [], "s", mfc="white", mec="0.3", label="AUPRC")
        ax.legend(loc="upper right")
    else:
        ax.set_ylabel("Test macro-F1 (Task B)")
ax = axes[1, 0]
short = ["Drug levels", "Bleeding", "CNS/breathing", "Blood pressure", "Electrolytes/glucose", "Heart rhythm",
         "Organ toxicity"]
for m, off in [("graphsage", -0.22), ("gin", 0), ("baseline_popularity", 0.22)]:
    v = PC[(PC.model == m) & (PC.seed == 0)].set_index("cls").loc[ev.CLASS_NAMES, "F1"].values
    ax.plot(v, np.arange(7) + off, "o", color=COL[m], ms=4.5, label=NAME[m])
ax.set_yticks(range(7))
ax.set_yticklabels(short)
ax.invert_yaxis()
ax.set_xlabel("Test F1 per type, seed 0")
ax.set_title("GIN trails GraphSAGE on every type")
ax.margins(0.05)
ax = axes[1, 1]
for m, c in [("graphsage", "AUROC_graphsage"), ("gin", "AUROC_gin"), ("baseline_popularity", "AUROC_popularity")]:
    ax.plot(range(len(DS)), DS[c], "-o", color=COL[m], ms=4.5, lw=1.2)
ax.set_xticks(range(len(DS)))
ax.set_xticklabels([f"{l}\nn={n}" for l, n in zip(DS.min_train_degree, DS.n)])
ax.set_xlabel("Training partners of the less-connected drug")
ax.set_ylabel("Test AUROC, seed 0")
ax.axhline(0.5, color="0.75", lw=0.8, ls=":")
ax.set_title("GIN flat; GraphSAGE gains with connections")
ax.margins(0.06)
for a, letter in zip(axes.ravel(), "abcd"):
    a.text(-0.22, 1.04, letter, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(h_pad=2.0, w_pad=2.5, rect=(0, 0.04, 1, 1))
fig.savefig(HERE / "gin_vs_graphsage_comparison.png")
print("wrote", HERE / "gin_vs_graphsage_comparison.png")
