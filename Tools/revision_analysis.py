"""
Additional analyses for the review round at Technologies (technologies-4771059). No new matches, no new training of the game model.

  trend        Did the participant's play change over the 100 human-baseline matches?
  rate         What would be lost if the 10 Hz logs had been sampled more slowly?
  bins         Does the ranking of the controllers depend on the range limit or the state bins?
  model        Leave-one-session-out sensitivity to the labeling horizon and the hidden size, and
               permutation importance of the feature groups (6 processes, a few minutes)

Usage (project root):  python Tools/revision_analysis.py trend rate bins model
Output: Tools/results/revision/*.txt
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_matches as am
from train import ACTIONS, FEATURES, MAX_GAP, build_decisions, fit

OUT = "Tools/results/revision"
DEF, ATK = {"Block", "CrouchBlock"}, {"Slash", "CrouchSlash"}
HB = "data/human_baseline"
CONDS = ["Random", "FSM", "ML", "MLAdj", "FM", "MLA_DP", "MLA_Tick"]


class Tee:
    def __init__(self, name):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, name), "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)


def human_decisions(raw, rng=4.5, horizon=3):
    raw = raw.dropna().copy()
    raw["cur"] = raw["action"]
    d = build_decisions(raw, horizon)
    d["label"] = [ACTIONS[a] for a in d["action"]]
    d["in_combo"] = d["cur"].isin([2, 3]).astype(int)
    return d[d["dist"] < rng].copy()


def react(d, labels=DEF):
    f = d[d["in_combo"] == 0]
    m = f["label"].isin(labels)
    oa = f["opp_attacking"] == 1
    return m[oa].mean() - m[~oa].mean()


def rate(d, labels):
    f = d[d["in_combo"] == 0]
    return f["label"].isin(labels).mean()


def bin_ids(d, edges):
    return d["opp_attacking"].astype(int).astype(str) + "_" + pd.cut(d["dist"], edges, include_lowest=True).astype(str)


def cjs(d, h, edges, min_n=30):
    hb, db = bin_ids(h, edges), bin_ids(d, edges)
    s = t = 0.0
    for b, w in hb.value_counts(normalize=True).items():
        x = d[db == b]
        if len(x) < min_n:
            continue
        s += w * am.js(am.dist_vec(x["label"]), am.dist_vec(h.loc[hb == b, "label"]))
        t += w
    return s / t


def npc_decisions():
    d = pd.concat([load("data/matches_swordcollider_v2/decisions_*.csv"), load("data/matches_mlagents_bc/decisions_*.csv")],
                  ignore_index=True)
    d["label"] = d.apply(am.npc_label, axis=1)
    return d


def baseline_with_match():
    """Assign each logged sample to a match: a new match starts when both HP return to 1 after a match with damage."""
    raw = load(HB + "/P01_S90_*.csv")
    full = (raw["self_hp"] == 1) & (raw["opp_hp"] == 1)
    raw["match"] = (full & ~full.shift(1, fill_value=True)).cumsum()
    return raw


EDGES = [0, 3.2, 3.6, 4.5]


def trend():
    p = Tee("human_trend.txt")
    m = load(HB + "/matches_*.csv").sort_values("match").reset_index(drop=True)
    raw = baseline_with_match()
    p("matches in table %d, matches found in log %d" % (len(m), raw["match"].nunique()))
    assert raw["match"].nunique() == len(m)
    dur = raw.groupby("match")["time"].agg(lambda t: t.max() - t.min())
    p("check: correlation of log segment length with match duration %.4f" % np.corrcoef(dur, m["duration_s"])[0, 1])
    d = human_decisions(raw)
    m["win"] = (m["outcome"] == "win").astype(int)
    g = d.groupby("match")
    per = pd.DataFrame({"n": g.size(), "attack": g.apply(lambda x: rate(x, ATK), include_groups=False),
                        "defense": g.apply(lambda x: rate(x, DEF), include_groups=False),
                        "crouch": g.apply(lambda x: rate(x, {"Crouch"}), include_groups=False)})
    m = m.join(per, on="match")

    p("\nBlocks of 25 matches")
    p("block | wins | hits landed | hits received | duration s | attack % | defense % | crouch % | def. reactivity")
    for b in range(4):
        x, y = m[m["match"] // 25 == b], d[d["match"] // 25 == b]
        p("%d-%d | %d | %.2f | %.2f | %.1f | %.1f | %.1f | %.1f | %.3f" % (25 * b + 1, 25 * b + 25, x["win"].sum(), x["npc_hits"].mean(),
          x["opp_hits"].mean(), x["duration_s"].mean(), 100 * rate(y, ATK), 100 * rate(y, DEF), 100 * rate(y, {"Crouch"}), react(y)))

    p("\nSpearman correlation with match index (n = 100), Holm over the tests")
    cols = ["win", "npc_hits", "opp_hits", "duration_s", "attack", "defense", "crouch"]
    r = [spearmanr(m["match"], m[c], nan_policy="omit") for c in cols]
    for c, x, a in zip(cols, r, am.holm(np.array([x.pvalue for x in r]))):
        p("  %-11s rho %+.3f  p %.4f  Holm p %.4f" % (c, x.statistic, x.pvalue, a))
    h1, h2 = m[m["match"] < 50], m[m["match"] >= 50]
    p("wins, first vs second half: %d/50 vs %d/50, Fisher p = %.3f" % (h1["win"].sum(), h2["win"].sum(),
      fisher_exact([[h1["win"].sum(), 50 - h1["win"].sum()], [h2["win"].sum(), 50 - h2["win"].sum()]])[1]))

    d1, d2 = d[d["match"] < 50], d[d["match"] >= 50]
    obs_js = am.js(am.dist_vec(d1["label"]), am.dist_vec(d2["label"]))
    obs_c, obs_r = cjs(d1, d2, EDGES), react(d2) - react(d1)
    rng = np.random.default_rng(0)
    parts = {k: v for k, v in d.groupby("match")}
    keys = np.array(list(parts))
    nj, nc, nr = [], [], []
    for _ in range(1000):
        k = rng.permutation(keys)
        a, b = pd.concat([parts[i] for i in k[:50]]), pd.concat([parts[i] for i in k[50:]])
        nj.append(am.js(am.dist_vec(a["label"]), am.dist_vec(b["label"])))
        nc.append(cjs(a, b, EDGES)); nr.append(react(b) - react(a))
    pv = lambda null, o: (1 + np.sum(np.asarray(null) >= o)) / (1 + len(null))
    p("\nFirst vs second half of the matches (permutation of matches, 1000 draws)")
    p("  JS %.4f (null mean %.4f, 95th pct %.4f), p = %.3f" % (obs_js, np.mean(nj), np.percentile(nj, 95), pv(nj, obs_js)))
    p("  conditional JS %.4f (null mean %.4f, 95th pct %.4f), p = %.3f" % (obs_c, np.mean(nc), np.percentile(nc, 95), pv(nc, obs_c)))
    p("  defensive reactivity %.3f -> %.3f, difference %+.3f, p = %.3f (two-sided)" % (react(d1), react(d2), obs_r, pv(np.abs(nr), abs(obs_r))))
    tab = pd.DataFrame({"first half": am.dist_vec(d1["label"]) * 100, "second half": am.dist_vec(d2["label"]) * 100}, index=am.ACTIONS)
    p(tab.round(1).to_string())

    p("\nConditional JS of the controllers against each half")
    npc = npc_decisions(); npc = npc[npc["dist"] < 4.5]
    for c in CONDS:
        x = npc[npc["condition"] == c]
        p("  %-9s first %.3f  second %.3f  all %.3f" % (c, cjs(x, d1, EDGES), cjs(x, d2, EDGES), cjs(x, d, EDGES)))


def rate_analysis():
    p = Tee("sampling_rate.txt")
    raw = load("data/human/*.csv").dropna()
    dt = raw.groupby("session_id")["time"].diff()
    p("logged interval: median %.3f s, 95th pct %.3f s" % (dt.median(), dt[dt <= MAX_GAP].quantile(.95)))
    seqs = []
    for _, g in raw.groupby("session_id"):
        g = g.sort_values("time")
        for _, s in g.groupby((g["time"].diff() > MAX_GAP).cumsum()):
            seqs.append(s.reset_index(drop=True))

    def events(col_vals):
        v = np.asarray(col_vals)
        st = np.r_[0, np.where(v[1:] != v[:-1])[0] + 1]
        return st, np.r_[st[1:], len(v)]

    rec = []
    for s in seqs:
        a = s["action_name"].to_numpy()
        for i, j in zip(*events(a)):
            if i > 0 and j < len(a):
                rec.append((a[i], (j - i) * 0.1))
    ev = pd.DataFrame(rec, columns=["action", "s"])
    p("\nDuration of complete action episodes (s)")
    p(ev.groupby("action")["s"].describe(percentiles=[.1, .5, .9]).round(2).to_string())
    act = ~ev["action"].isin(["Idle", "Move", "Crouch"])
    p("free-state episodes (Idle/Move/Crouch): %d; shorter than 0.2 s %.1f%%, 0.3 s %.1f%%, 0.5 s %.1f%%" % (
        (~act).sum(), *[100 * (ev.loc[~act, "s"] < t - 1e-6).mean() for t in (.2, .3, .5)]))
    p("locked-action episodes: %d; shorter than 0.5 s %.1f%%" % (act.sum(), 100 * (ev.loc[act, "s"] < .5 - 1e-6).mean()))

    p("\nIf only every k-th sample had been kept (mean over all k phases)")
    p("interval s | action episodes missed % | free-state episodes missed % | mean delay in seeing an opponent attack onset s | decision samples")
    for k in (1, 2, 3, 5):
        miss = [0, 0]; tot = [0, 0]; delay = []; n = []
        for ph in range(k):
            for s in seqs:
                a = s["action_name"].to_numpy()
                for i, j in zip(*events(a)):
                    fr = int(a[i] in ("Idle", "Move", "Crouch"))
                    tot[fr] += 1
                    miss[fr] += not any((q - ph) % k == 0 for q in range(i, j))
                oa = s["opp_attacking"].to_numpy()
                for i in np.where((oa[1:] == 1) & (oa[:-1] == 0))[0] + 1:
                    delay.append(((ph - i) % k) * 0.1)
        p("%.1f | %.1f | %.1f | %.2f" % (k / 10, 100 * miss[0] / tot[0], 100 * miss[1] / tot[1], np.mean(delay)))


def bins():
    p = Tee("bin_sensitivity.txt")
    npc = npc_decisions()
    refs = {"training sessions": load("data/human/*.csv"), "human baseline": load(HB + "/P01_S90_*.csv")}
    schemes = {"range 4.5, 3 bins (paper)": [0, 3.2, 3.6, 4.5], "range 4.0": [0, 3.2, 3.6, 4.0], "range 5.0": [0, 3.2, 3.6, 5.0],
               "no distance bins": [0, 4.5], "2 bins": [0, 3.4, 4.5], "5 bins": [0, 3.0, 3.2, 3.4, 3.8, 4.5]}
    for rn, raw in refs.items():
        p("\nConditional JS, reference: " + rn)
        p("%-28s" % "scheme" + " ".join("%8s" % c for c in CONDS))
        for name, e in schemes.items():
            h = human_decisions(raw, e[-1]); x = npc[npc["dist"] < e[-1]]
            p("%-28s" % name + " ".join("%8.3f" % cjs(x[x["condition"] == c], h, e) for c in CONDS))
        p("Defensive reactivity by range limit (human last)")
        for r in (4.0, 4.5, 5.0):
            h = human_decisions(raw, r); x = npc[npc["dist"] < r]
            p("%-28s" % ("range %.1f" % r) + " ".join("%8.3f" % react(x[x["condition"] == c]) for c in CONDS) + " %8.3f" % react(h))


GROUPS = {"spatial relation": ["dist", "rel_x", "rel_z", "self_facing", "opp_facing"],
          "health": ["self_hp", "opp_hp"], "motion": ["self_speed", "opp_speed", "closing_speed"],
          "opponent action": ["opp_attacking", "opp_blocking", "opp_crouching", "opp_jumping"],
          "timing": ["self_t_since_atk", "opp_t_since_atk"],
          "own action": ["self_cur_attack", "self_cur_defense", "self_cur_move"]}


SETTINGS = [("horizon 0.1 s", 1, 64), ("horizon 0.2 s", 2, 64), ("horizon 0.3 s, 64 units (paper)", 3, 64),
            ("horizon 0.5 s", 5, 64), ("horizon 1.0 s", 10, 64), ("32 units", 3, 32), ("128 units", 3, 128)]


def model_job(job):
    """One setting and one held-out session, 5 seeds."""
    import torch
    from heldout_eval import class_log_weights, dtype_key, metrics, softmax
    torch.set_num_threads(1)
    (name, hz, hid), s = job
    raw = load("data/human/*.csv").dropna(subset=FEATURES + ["action"])
    raw["cur_action"] = raw["action"]
    K = len(ACTIONS)
    df = build_decisions(raw, hz)
    fr = df[df["cur_action"].isin([0, 1, 8])]
    sess = df["session_id"].str.extract(r"^(P\d+_S\d+)")[0]
    tr, te = df[sess != s], df[sess == s]
    x, y = tr[FEATURES].to_numpy(np.float32), tr["action"].to_numpy(np.int64)
    xt, yt = te[FEATURES].to_numpy(np.float32), te["action"].to_numpy(np.int64)
    ktr, kte = dtype_key(tr, 4.5), dtype_key(te, 4.5)
    P = np.zeros((len(te), K))
    for k in np.unique(kte):
        c = np.bincount(y[ktr == k], minlength=K) + 0.5
        P[kte == k] = c / c.sum()
    fm, lw, ms, perm = metrics(P, yt, te, 4.5), class_log_weights(y, "sqrt"), [], []
    rng = np.random.default_rng(0)
    for sd in range(5):
        mdl = fit(x, y, sd, 60, 1e-3, 128, hid, "sqrt")
        f = lambda z: softmax(mdl(torch.tensor(z)).detach().numpy().astype(float) - lw)
        ms.append(metrics(f(xt), yt, te, 4.5))
        if name.endswith("(paper)"):
            for g, cols in GROUPS.items():
                z = xt.copy(); ix = [FEATURES.index(c) for c in cols]
                z[:, ix] = z[rng.permutation(len(z))][:, ix]
                q = metrics(f(z), yt, te, 4.5)
                perm.append((g, s, q["NLL_bits"] - ms[-1]["NLL_bits"], q["react_pred"]))
    a = pd.DataFrame(ms).mean()
    return name, len(df), 100 * (fr["action"] != fr["cur_action"]).mean(), (fm["NLL_bits"], a["NLL_bits"], a["react_pred"], a["react_true"]), perm


def model():
    from concurrent.futures import ProcessPoolExecutor
    from scipy.stats import wilcoxon
    p = Tee("model_sensitivity.txt")
    jobs = [(c, "P01_S%02d" % s) for c in SETTINGS for s in range(1, 8)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(model_job, jobs))
    p("MLP + logit adjustment, 60 epochs, leave-one-session-out, mean of 7 sessions, 5 seeds")
    p("setting | n | NLL FM | NLL MLP-LA | sessions better than FM | Wilcoxon p | reactivity predicted | observed | share of free samples with a new action")
    for name, _, _ in SETTINGS:
        q = [r for r in res if r[0] == name]
        r = np.array([k[3] for k in q])
        p("%s | %d | %.3f | %.3f | %d/7 | %.3f | %.3f | %.3f | %.1f%%" % (name, q[0][1], r[:, 0].mean(), r[:, 1].mean(),
          (r[:, 1] < r[:, 0]).sum(), wilcoxon(r[:, 1] - r[:, 0]).pvalue, r[:, 2].mean(), r[:, 3].mean(), q[0][2]))
    p("\nPermutation of feature groups on held-out sessions (paper setting): increase in NLL (bits), predicted defensive reactivity")
    d = pd.DataFrame([v for r in res for v in r[4]], columns=["g", "s", "d", "r"]).groupby(["g", "s"]).mean()
    for g in GROUPS:
        x = d.loc[g]
        p("  %-17s %+.3f  (range over sessions %.3f to %.3f)  reactivity %.3f" % (g, x["d"].mean(), x["d"].min(), x["d"].max(), x["r"].mean()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in sys.argv[1:]:
        {"trend": trend, "rate": rate_analysis, "bins": bins, "model": model}[a]()
