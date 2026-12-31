"""
Checks of the main result (Sections 3.4-3.6), added after an audit of the analysis. Uses the archived logs only.

  reference   Bootstrap that resamples the human reference (training sessions, baseline matches) as well as the matches
  labels      Conditional JS and defensive reactivity when human labels are corrected for the animation transition that
              precedes a logged action (0.20-0.25 s), and without the samples recorded while the player was crouching
  time        Time-based measures against both human references, with the same correction
  range       Chosen actions beyond 4.5 m, per-match action entropy

Usage (project root): python Tools/robustness_checks.py      Output: Tools/results/revision/robustness.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_matches as am
import revision_analysis as ra
import time_metrics as tm
from train import MAX_GAP

CONDS, FREE = ra.CONDS, {"Idle", "Move", "Crouch"}
LOCKED = {"Slash", "Block", "CrouchBlock", "CrouchSlash", "Jump"}
NEXT = {"Slash": "Slash2", "Slash2": "Slash3"}


def bins(d):
    return d["opp_attacking"].to_numpy(int) * 3 + np.digitize(d["dist"], ra.EDGES[1:3], right=True)


def cube(d, unit):
    """counts[unit, state bin, action]"""
    u = pd.factorize(unit)[0]
    c = np.zeros((u.max() + 1, 6, 10))
    np.add.at(c, (u, bins(d), d["label"].map(am.ACTIONS.index).to_numpy()), 1)
    return c


def cjs(p, h, min_n=30):
    w, s, t = h.sum(1), 0.0, 0.0
    for b in range(6):
        if p[b].sum() >= min_n and w[b] > 0:
            s += w[b] * am.js(p[b] / p[b].sum(), h[b] / w[b]); t += w[b]
    return s / t


def js(p, h):
    return am.js(p.sum(0) / p.sum(), h.sum(0) / h.sum())


def segments(raw):
    for _, g in raw.dropna().groupby("session_id"):
        g = g.sort_values("time")
        for _, s in g.groupby((g["time"].diff() > MAX_GAP).cumsum()):
            yield s


def human_labels(raw, lag, horizon=3):
    """As build_decisions, but the new action must be logged lag+1 ... lag+horizon samples later; samples that lie
    within lag samples before a logged locked action (animation already changing) are dropped."""
    out = []
    for s in segments(raw):
        a, d, o = s["action_name"].to_numpy(), s["dist"].to_numpy(), s["opp_attacking"].to_numpy()
        n = len(a)
        for i in range(n - 1):
            if a[i] in FREE:
                j = next((j for j in range(i + 1, min(n, i + 1 + lag + horizon)) if a[j] != a[i]), None)
                if j is not None and j - i <= lag and a[j] not in FREE:
                    continue
                out.append((d[i], o[i], a[i], a[i] if j is None else a[j]))
            elif a[i] in NEXT and (i == 0 or a[i - 1] != a[i]):
                e = i
                while e + 1 < n and a[e + 1] == a[i]:
                    e += 1
                go = e + 1 < n and a[e + 1] == NEXT[a[i]]
                out.append((d[i], o[i], a[i], NEXT[a[i]] if go else "Idle"))
    x = pd.DataFrame(out, columns=["dist", "opp_attacking", "cur", "label"])
    x["in_combo"] = x["cur"].isin(list(NEXT)).astype(int)
    return x[x["dist"] < 4.5]


def human_time(raw, lag):
    """Time-based measures with each locked action starting lag samples before its logged onset."""
    rows = []
    for s in segments(raw):
        if len(s) < 20:
            continue
        a = s["action_name"].to_numpy(object)
        b = a.copy()
        for i in range(1, len(a)):
            if a[i] != a[i - 1] and a[i] in LOCKED:
                for j in range(max(0, i - lag), i):
                    if a[j] in FREE:
                        b[j] = a[i]
        m = tm.episode_metrics(s["time"], b, s["dist"] < tm.RANGE, s["opp_attacking"], 0.25)
        if m:
            rows.append(m)
    return pd.DataFrame(rows)


def shares(d):
    v = np.array([np.average(d["time_" + s], weights=d["inrange_s"]) for s in tm.STATES])
    return v / v.sum()


def main():
    p = ra.Tee("robustness.txt")
    raws = {"training sessions": ra.load("data/human/*.csv"), "human baseline": ra.baseline_with_match()}
    alld = ra.npc_decisions()
    npc = alld[alld["dist"] < 4.5]
    P = {c: cube(g, g["run"] + "_" + g["match"].astype(str)) for c, g in npc.groupby("condition")}
    row = lambda f: " ".join("%s %.3f" % (c, f(c)) for c in CONDS)

    p("1. Bootstrap over matches with the human reference fixed (as in Table 7) or resampled (2000 resamples): mean [95% interval]")
    for name, raw in raws.items():
        h = ra.human_decisions(raw)
        H = cube(h, h["session_id"].str[:7] if name.startswith("training") else h["match"])
        for mode in ("fixed", "resampled"):
            rng = np.random.default_rng(1)
            pick = lambda c: c[rng.integers(0, len(c), len(c))].sum(0)
            C, J = {c: [] for c in CONDS}, {c: [] for c in CONDS}
            for _ in range(2000):
                r = pick(H) if mode == "resampled" else H.sum(0)
                for c in CONDS:
                    x = pick(P[c]); C[c].append(cjs(x, r)); J[c].append(js(x, r))
            for a, b in (("MLAdj", "FM"), ("MLAdj", "ML"), ("MLAdj", "MLA_DP")):
                q = [("%.3f [%.3f, %.3f]" % (np.mean(d), *np.percentile(d, [2.5, 97.5]))) for d in
                     (np.subtract(C[a], C[b]), np.subtract(J[a], J[b]))]
                p("  %s, reference %s (%d units): %s - %s  conditional JS %s | JS %s" % (name, mode, len(H), a, b, *q))

    p("\n2. Human labels corrected by lag samples of 0.1 s (0 = main analysis)")
    for name, raw in raws.items():
        for lag in (0, 1, 2, 3):
            h = human_labels(raw, lag); H = cube(h, np.zeros(len(h))).sum(0)
            p("  %s, lag %d, n %d: conditional JS %s | human reactivity %.3f" % (name, lag, len(h), row(lambda c: cjs(P[c].sum(0), H)), ra.react(h)))
        h = human_labels(raw, 0); h = h[h["cur"] != "Crouch"]; H = cube(h, np.zeros(len(h))).sum(0)
        p("  %s, without samples while crouching, n %d: conditional JS %s | JS %s | human reactivity %.3f" % (
            name, len(h), row(lambda c: cjs(P[c].sum(0), H)), row(lambda c: js(P[c].sum(0), H)), ra.react(h)))

    p("\n3. Time within 4.5 m: JS divergence of the time shares")
    E = {c: g for c, g in tm.npc_episodes(alld).groupby("condition")}
    for name, raw in raws.items():
        for lag in (0, 2, 3):
            t = human_time(raw, lag); s = shares(t)
            p("  %s, lag %d: %s | human: idle %.1f%%, median idle bout %.2f s, defended within 1 s %.1f%%, median reaction %.2f s" % (
                name, lag, row(lambda c: am.js(shares(E[c]), s)), 100 * s[0], t["bout_Idle_median_s"].median(),
                100 * np.nansum(t["defended_within_1s"] * t["opp_attacks"]) / t["opp_attacks"].sum(), t["reaction_median_s"].median()))

    p("\n4. Beyond 4.5 m: share of Move and Idle among the chosen actions")
    far = alld[alld["dist"] >= 4.5].groupby("condition")["chosen"]
    p("  Move " + row(lambda c: (far.get_group(c) == "Move").mean())); p("  Idle " + row(lambda c: (far.get_group(c) == "Idle").mean()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
