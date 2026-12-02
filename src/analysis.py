"""Final analysis (report Section 5): the three research questions, the out-of-sample comparison
with baselines and the sensitivity analysis. Every number, table and figure it reports is written
to docs/report/generated/ and figures/.

  RQ1  Does the state of a top-order batter's innings change the distribution of his next innings?
       Pooled chi-squared test of equal rows, and a within-batter permutation test that removes
       differences in talent between batters.
  RQ2  Does selection respond to form? Pr(D | state) with 95% intervals, a two-proportion z test,
       a stricter definition of "dropped" (A8) and batting-order demotions (A7).
  RQ3  Does the Markov chain predict held-out seasons better than baselines that ignore the last
       innings? Train 2008-2021, test 2022-2026; log-loss and Brier score.
  Sensitivity: the run thresholds, the pool's minimum innings and the top-order cutoff, one at a time.

Run:  python src/analysis.py        (about 30 seconds)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import config as C
from load_data import drop_events, flatten_chains, innings_level, load_all
from methods import my_count_transitions, my_row_normalize
from report_utils import FIG, GEN, Macros, tex_num, tex_table, write_tex

COL = {"F": "#9DB0C4", "S": "#C98A1A", "B": "#1F6B43", "D": "#B3142D", "ink": "#17231C", "grey": "#8A968E"}
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


# ------------------------------------------------------------------------------ helpers
def transitions(chains):
    """All (from, to) pairs of a {player: [chain, ...]} dict, as two int arrays of length L."""
    a, b = [], []
    for pid in chains:
        for c in chains[pid]:
            a += c[:-1]; b += c[1:]
    return np.array(a, dtype=int), np.array(b, dtype=int)


def per_player_pairs(chains, drop_d=True):
    """List of (from, to) int arrays, one per batter; drop_d removes transitions into D."""
    out = []
    for pid in chains:
        a = np.array([x for c in chains[pid] for x in c[:-1]], dtype=int)
        b = np.array([x for c in chains[pid] for x in c[1:]], dtype=int)
        if drop_d:
            keep = b != 3
            a, b = a[keep], b[keep]
        if len(a):
            out.append((a, b))
    return out


def form_gap(pairs):
    """Pr(B next | B now) - Pr(B next | F now), pooled over the given per-batter pairs."""
    n = np.zeros((3, 3))
    for a, b in pairs:
        np.add.at(n, (a, b), 1)
    return n[2, 2] / n[2].sum() - n[0, 2] / n[0].sum()


def permutation_test(pairs, n_perm, rng):
    """Within-batter permutation test of the form gap.
    Shuffling each batter's next states among his own transitions keeps his mix of outcomes
    (talent) and destroys only their order. Returns (observed, null array, two-sided p)."""
    obs = form_gap(pairs)
    null = np.array([form_gap([(a, rng.permutation(b)) for a, b in pairs]) for _ in range(n_perm)])
    centre = null.mean()
    p = (np.sum(np.abs(null - centre) >= abs(obs - centre)) + 1) / (n_perm + 1)
    return obs, null, p


def chi2_rows_equal(n3):
    """Pearson chi-squared test that all rows of a k x k count matrix share one distribution."""
    n3 = np.asarray(n3, float)
    E = n3.sum(1, keepdims=True) * n3.sum(0, keepdims=True) / n3.sum()
    x2 = ((n3 - E) ** 2 / E).sum()
    df = (n3.shape[0] - 1) * (n3.shape[1] - 1)
    return x2, df, stats.chi2.sf(x2, df)


def prop_ci(k, n):
    p = k / n
    return p, 1.96 * np.sqrt(p * (1 - p) / n)


def demotion_rates(apps, top):
    """A7 follow-up: share of innings followed, in the team's next match, by season end
    (censoring) or by a match the batter played without a top-order innings (a demotion)."""
    sel = set(zip(apps.player_id, apps.season, apps.team, apps.game_no))
    tops = {(t.player_id, t.season, t.team, t.game_no) for t in top.itertuples()}
    last = apps.groupby(["season", "team"]).game_no.max().to_dict()
    vis, season_end, demoted = np.zeros(3), np.zeros(3), np.zeros(3)
    for t in top.itertuples():
        vis[t.state] += 1
        nxt = (t.player_id, t.season, t.team, t.game_no + 1)
        if t.game_no + 1 > last[(t.season, t.team)]:
            season_end[t.state] += 1
        elif nxt in sel and nxt not in tops:
            demoted[t.state] += 1
    return season_end / vis, demoted / vis, vis


# ------------------------------------------------------------------------------ RQ3 models
def smoothed_rows(counts, alpha=C.SMOOTH_ALPHA):
    """Add-alpha smoothing: (n_ij + alpha) / (n_i + k alpha). Keeps every probability above 0."""
    counts = np.asarray(counts, float) + alpha
    return counts / counts.sum(axis=1, keepdims=True)


def log_loss_and_brier(prob_rows, y, k):
    """prob_rows: (L, k) predicted probabilities, y: (L,) observed classes.
    Returns per-transition log-loss (nats) and Brier score, both arrays of length L."""
    onehot = np.eye(k)[y]
    ll = -np.log(prob_rows[np.arange(len(y)), y])
    brier = ((prob_rows - onehot) ** 2).sum(axis=1)
    return ll, brier


def evaluate_models(train_chains, test_chains):
    """Out-of-sample comparison on two tasks.
    Task A (3 classes): the next innings' state, given the batter played and batted top-order.
    Task B (2 classes): whether the batter is dropped before his next innings.
    Models: uniform; independent (one distribution for every current state, i.e. 'form does not
    matter'); per-batter (each batter's own distribution, shrunk to the pooled one: talent);
    Markov chain (one row per current state)."""
    res = {}
    tr_a, tr_b = transitions(train_chains)
    te_a, te_b = transitions(test_chains)
    # per-batter test transitions (for the per-batter baseline)
    te_pid = np.concatenate([[pid] * sum(len(c) - 1 for c in test_chains[pid]) for pid in test_chains]) if test_chains else np.array([])
    for task in ("A", "B"):
        if task == "A":
            k, ktr, kte = 3, tr_b < 3, te_b < 3
            ytr, yte = tr_b[ktr], te_b[kte]
        else:
            k, ktr, kte = 2, np.ones_like(tr_b, bool), np.ones_like(te_b, bool)
            ytr, yte = (tr_b == 3).astype(int), (te_b == 3).astype(int)
        xtr, xte = tr_a[ktr], te_a[kte]
        L = len(yte)
        n_markov = np.zeros((3, k)); np.add.at(n_markov, (xtr, ytr), 1)
        P_markov = smoothed_rows(n_markov)
        p_indep = smoothed_rows(n_markov.sum(0, keepdims=True))[0]
        models = {"Uniform": np.full((L, k), 1 / k),
                  "Independent (no form)": np.tile(p_indep, (L, 1)),
                  "Markov chain": P_markov[xte]}
        # per-batter talent baseline: each batter's own distribution, with a prior of 20 pseudo-counts
        prior = 20.0
        own = {}
        for pid in train_chains:
            a, b = [], []
            for c in train_chains[pid]:
                a += c[:-1]; b += c[1:]
            b = np.array(b)
            yb = b[b < 3] if task == "A" else (b == 3).astype(int)
            cnt = np.bincount(yb, minlength=k).astype(float)
            own[pid] = (cnt + prior * p_indep) / (cnt.sum() + prior)
        pids = te_pid[kte]
        models["Per-batter (talent)"] = np.array([own.get(p, p_indep) for p in pids])
        rows = {}
        base_ll, _ = log_loss_and_brier(models["Independent (no form)"], yte, k)
        for name, probs in models.items():
            ll, br = log_loss_and_brier(probs, yte, k)
            d = base_ll - ll                                   # > 0: better than "no form"
            rows[name] = dict(log_loss=float(ll.mean()), brier=float(br.mean()),
                              gain=float(d.mean()), gain_ci=float(1.96 * d.std(ddof=1) / np.sqrt(L)))
        res[task] = dict(n_test=int(L), n_train=int(len(ytr)), models=rows,
                         P_markov=P_markov.round(4).tolist(), p_indep=p_indep.round(4).tolist())
    return res


# ------------------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(C.SEED)
    d = load_all()
    apps, top, chains = d["apps"], d["top"], d["chains"]
    m = Macros("final_numbers.tex")
    out = {}

    # ---------------- RQ1: form
    n_full = my_count_transitions(flatten_chains(chains), 3, 4)
    n3 = n_full[:, :3]
    P3 = my_row_normalize(n3)
    x2, df, p_chi = chi2_rows_equal(n3)
    pairs = per_player_pairs(chains)
    obs, null, p_perm = permutation_test(pairs, C.N_PERM, rng)
    big = [prop_ci(n3[i, 2], n3[i].sum()) for i in range(3)]
    out["rq1"] = dict(P3=P3.round(4).tolist(), chi2=x2, df=df, p_chi=p_chi, gap=obs,
                      null_mean=float(null.mean()), null_lo=float(np.percentile(null, 2.5)),
                      null_hi=float(np.percentile(null, 97.5)), p_perm=p_perm)
    print(f"RQ1: P(B|F,S,B) = {[round(float(b[0]), 3) for b in big]}, chi2 = {x2:.2f} (df {df}), p = {p_chi:.3f}")
    print(f"     form gap {obs:.4f}, within-batter null mean {null.mean():.4f}, permutation p = {p_perm:.3f}")
    for i, s in enumerate("FSB"):
        m[f"fBig{s}"] = f"{big[i][0]:.3f}"; m[f"fBigCI{s}"] = f"{big[i][1]:.3f}"
    m["fChi"], m["fChiDf"], m["fChiP"] = f"{x2:.2f}", str(df), f"{p_chi:.2f}"
    m["fGap"], m["fNullMean"], m["fPermP"] = f"{obs:.3f}", f"{null.mean():+.3f}", f"{p_perm:.3f}"
    m["fNullLo"], m["fNullHi"], m["fNPerm"] = f"{np.percentile(null, 2.5):+.3f}", f"{np.percentile(null, 97.5):+.3f}", f"{C.N_PERM:,}".replace(",", "{,}")

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, s in enumerate("FSB"):
        ax.bar(i, big[i][0], yerr=big[i][1], color=COL[s], capsize=6, width=0.6)
        ax.text(i, big[i][0] + big[i][1] + 0.006, f"{big[i][0]:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0.30, 0.47); ax.set_xticks(range(3), ["after a Fail", "after a Start", "after a Big score"])
    ax.set_ylabel(r"$\Pr$(next innings is Big)"); ax.set_title(f"rows of P are equal: $\\chi^2$ p = {p_chi:.2f}  (axis starts at 0.30)", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "final_rq1.png"); plt.close()

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(null, bins=40, color=COL["grey"], alpha=0.7, label="within-batter shuffles (no form)")
    ax.axvline(obs, color=COL["D"], lw=2.5, label=f"real order: {obs:.3f}")
    ax.axvline(null.mean(), color=COL["ink"], ls="--", lw=1.5, label=f"no-form baseline: {null.mean():+.3f}")
    ax.set_xlabel(r"form gap  $\Pr(B\mid B)-\Pr(B\mid F)$"); ax.set_ylabel("number of shuffles"); ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "final_permutation.png"); plt.close()

    # top-10 batters
    names = top.drop_duplicates("player_id").set_index("player_id").player
    indiv = []
    for pid in top.player_id.value_counts().index[:10]:
        a = per_player_pairs({pid: chains[pid]})
        nn = np.zeros((3, 3))
        for x, y in a:
            np.add.at(nn, (x, y), 1)
        pb, hb = prop_ci(nn[2, 2], nn[2].sum()); pf, hf = prop_ci(nn[0, 2], nn[0].sum())
        indiv.append((names[pid], int((top.player_id == pid).sum()), pb - pf, np.sqrt((hb / 1.96) ** 2 + (hf / 1.96) ** 2) * 1.96))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, (nm, ni, g, h) in enumerate(indiv[::-1]):
        ax.plot([g - h, g + h], [k, k], color=COL["B"], lw=3, solid_capstyle="round")
        ax.plot(g, k, "o", color=COL["ink"])
    ax.axvline(0, color=COL["grey"], ls=":")
    ax.set_yticks(range(len(indiv)), [f"{nm} ({ni})" for nm, ni, _, _ in indiv[::-1]])
    ax.set_xlabel(r"form gap  $\Pr(B\mid B)-\Pr(B\mid F)$, 95% interval")
    plt.tight_layout(); plt.savefig(FIG / "final_batters.png"); plt.close()
    m["fBattersCrossZero"] = str(sum(1 for _, _, g, h in indiv if g - h < 0 < g + h))

    # ---------------- RQ2: selection
    P4 = my_row_normalize(n_full)
    drop = [prop_ci(n_full[i, 3], n_full[i].sum()) for i in range(3)]
    pF, pB = drop[0][0], drop[2][0]
    nF, nB = n_full[0].sum(), n_full[2].sum()
    pool = (n_full[0, 3] + n_full[2, 3]) / (nF + nB)
    z = (pF - pB) / np.sqrt(pool * (1 - pool) * (1 / nF + 1 / nB))
    ev = drop_events(apps, top)
    all_d = np.array([sum(1 for s, b in ev if s == i) for i in range(3)])
    back = np.array([sum(1 for s, b in ev if s == i and b) for i in range(3)])
    strict = (all_d - back) / (n_full.sum(axis=1) - back)
    season_end, demoted, _ = demotion_rates(apps, top)
    out["rq2"] = dict(drop=[x[0] for x in drop], drop_ci=[x[1] for x in drop], ratio=pF / pB, z=z,
                      strict=strict.tolist(), strict_ratio=strict[0] / strict[2], share_one_match=back.sum() / all_d.sum(),
                      season_end=season_end.tolist(), demoted=demoted.tolist())
    print(f"RQ2: P(D|F,S,B) = {[round(float(x[0]), 3) for x in drop]}, ratio {pF / pB:.2f}, z = {z:.1f}; strict ratio {strict[0] / strict[2]:.2f}")
    for i, s in enumerate("FSB"):
        m[f"fDrop{s}"], m[f"fDropCI{s}"] = f"{drop[i][0]:.3f}", f"{drop[i][1]:.3f}"
        m[f"fStrict{s}"], m[f"fDemote{s}"], m[f"fSeasonEnd{s}"] = f"{strict[i]:.3f}", f"{demoted[i]:.3f}", f"{season_end[i]:.3f}"
    m["fDropRatio"], m["fDropZ"], m["fStrictRatio"] = f"{pF / pB:.1f}", f"{z:.1f}", f"{strict[0] / strict[2]:.1f}"
    m["fOneMatch"] = f"{100 * back.sum() / all_d.sum():.0f}\\%"

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    xs = np.arange(3)
    axes[0].bar(xs, [x[0] for x in drop], yerr=[x[1] for x in drop], color=[COL[s] for s in "FSB"], capsize=4)
    axes[0].bar(xs + 0.0, strict, width=0.35, color="none", edgecolor=COL["ink"], ls="--", lw=1.2, label="absent 2+ matches")
    axes[0].set_xticks(xs, ["after F", "after S", "after B"]); axes[0].set_ylabel(r"$\Pr(D\mid$ state$)$"); axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("dropped from the next match", fontsize=10)
    axes[1].bar(xs - 0.18, demoted, width=0.36, color=[COL[s] for s in "FSB"], label="moved out of top 4")
    axes[1].bar(xs + 0.18, season_end, width=0.36, color="none", edgecolor=COL["ink"], label="season ended")
    axes[1].set_xticks(xs, ["after F", "after S", "after B"]); axes[1].set_ylabel("share of innings"); axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("sequence ends without a drop", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "final_selection.png"); plt.close()

    # ---------------- RQ3: out-of-sample
    tr_top, tr_chains, _ = innings_level(apps, season_range=C.TRAIN_SEASONS)
    te_top, te_chains, _ = innings_level(apps, season_range=C.TEST_SEASONS, pool=set(tr_top.player_id))
    oos = evaluate_models(tr_chains, te_chains)
    out["rq3"] = oos
    order = ["Uniform", "Independent (no form)", "Per-batter (talent)", "Markov chain"]
    for task, label in (("A", "next innings F/S/B"), ("B", "dropped or not")):
        rows = []
        for nm in order:
            r = oos[task]["models"][nm]
            rows.append([nm, f"{r['log_loss']:.4f}", f"{r['brier']:.4f}",
                         "--" if nm == "Independent (no form)" else f"{r['gain']:+.4f} $\\pm$ {r['gain_ci']:.4f}"])
        write_tex(f"final_oos_{task}.tex", tex_table(
            ["Model", "Log-loss (nats)", "Brier score", "Gain over independent"], rows, align="lrrr",
            caption=f"Out-of-sample prediction, task {task} ({label}): trained on {C.TRAIN_SEASONS[0]}--{C.TRAIN_SEASONS[1]} "
                    f"({oos[task]['n_train']:,} transitions), tested on {C.TEST_SEASONS[0]}--{C.TEST_SEASONS[1]} "
                    f"({oos[task]['n_test']:,} transitions). Lower is better; the gain is the mean reduction in log-loss "
                    f"against the independent (no-form) baseline, with a 95\\% interval.".replace(",", "{,}"),
            label=f"tab:oos{task}"))
        print(f"RQ3 task {task}: " + ", ".join(f"{nm}: {oos[task]['models'][nm]['log_loss']:.4f}" for nm in order))
    mA, mB = oos["A"]["models"], oos["B"]["models"]
    m["fOosNA"], m["fOosNB"] = f"{oos['A']['n_test']:,}".replace(",", "{,}"), f"{oos['B']['n_test']:,}".replace(",", "{,}")
    m["fGainA"], m["fGainACI"] = f"{mA['Markov chain']['gain']:+.4f}", f"{mA['Markov chain']['gain_ci']:.4f}"
    m["fGainB"], m["fGainBCI"] = f"{mB['Markov chain']['gain']:+.4f}", f"{mB['Markov chain']['gain_ci']:.4f}"
    m["fLLAMarkov"], m["fLLAIndep"] = f"{mA['Markov chain']['log_loss']:.4f}", f"{mA['Independent (no form)']['log_loss']:.4f}"
    m["fLLBMarkov"], m["fLLBIndep"] = f"{mB['Markov chain']['log_loss']:.4f}", f"{mB['Independent (no form)']['log_loss']:.4f}"
    m["fLLAUniform"] = f"{mA['Uniform']['log_loss']:.4f}"

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, task, title in ((axes[0], "A", "Task A: next innings (F/S/B)"), (axes[1], "B", "Task B: dropped or not")):
        vals = [oos[task]["models"][nm]["gain"] for nm in order[1:]]
        cis = [oos[task]["models"][nm]["gain_ci"] for nm in order[1:]]
        ax.bar(range(3), vals, yerr=cis, color=[COL["grey"], COL["S"], COL["B"]], capsize=4)
        ax.axhline(0, color=COL["ink"], lw=0.8)
        ax.set_xticks(range(3), ["independent", "per-batter", "Markov"]); ax.set_title(title, fontsize=10)
        ax.set_ylabel("log-loss reduction vs independent (nats)")
    plt.tight_layout(); plt.savefig(FIG / "final_oos.png"); plt.close()

    # ---------------- sensitivity (one factor at a time)
    settings = [("thresholds", t, dict(fail_max=t[0], start_max=t[1])) for t in C.SENS_THRESHOLDS]
    settings += [("min. innings", v, dict(min_innings=v)) for v in C.SENS_MIN_INNINGS if v != C.MIN_INNINGS]
    settings += [("top order", v, dict(top_order=v)) for v in C.SENS_TOP_ORDER if v != C.TOP_ORDER]
    sens = []
    for kind, val, kw in settings:
        t2, ch2, _ = innings_level(apps, **kw)
        nf = my_count_transitions(flatten_chains(ch2), 3, 4)
        _, _, pc = chi2_rows_equal(nf[:, :3])
        o2, nl2, pp2 = permutation_test(per_player_pairs(ch2), C.N_PERM_SENS, rng)
        dF, dB = nf[0, 3] / nf[0].sum(), nf[2, 3] / nf[2].sum()
        if kind == "thresholds":
            lab = f"F 0--{val[0]}, S {val[0] + 1}--{val[1]}, B {val[1] + 1}+"
        elif kind == "min. innings":
            lab = f"pool: {val}+ innings"
        else:
            lab = f"positions 1--{val}"
        default = (kind == "thresholds" and val == (C.FAIL_MAX, C.START_MAX))
        sens.append(dict(kind=kind, label=lab, default=default, batters=int(t2.player_id.nunique()), n=int(nf.sum()),
                         gap=o2, excess=o2 - nl2.mean(), p_perm=pp2, p_chi=pc, ratio=dF / dB, dF=dF, dB=dB))
        print(f"sens {lab:28s} batters {t2.player_id.nunique():3d}  gap {o2:+.3f}  excess {o2 - nl2.mean():+.3f}  p_perm {pp2:.3f}  p_chi {pc:.3f}  drop ratio {dF / dB:.1f}")
    out["sensitivity"] = sens
    rows = [[s["label"] + (" (ours)" if s["default"] else ""), f"{s['batters']}", f"{s['n']:,}".replace(",", "{,}"),
             f"{s['excess']:+.3f}", f"{s['p_perm']:.2f}", f"{s['p_chi']:.2f}", f"{s['ratio']:.1f}"] for s in sens]
    write_tex("final_sensitivity.tex", tex_table(
        ["Setting", "Batters", "Transitions", "Form gap $-$ baseline", "Perm. $p$", "$\\chi^2$ $p$", r"$\Pr(D\mid F)/\Pr(D\mid B)$"],
        rows, align="lrrrrrr",
        caption=f"Sensitivity analysis, one setting changed at a time. Form gap $-$ baseline: the observed "
                f"$\\Pr(B\\mid B)-\\Pr(B\\mid F)$ minus its mean under {C.N_PERM_SENS} within-batter shuffles (0 = no form).",
        label="tab:sensitivity"))
    exc = [s["excess"] for s in sens]; rat = [s["ratio"] for s in sens]
    m["fSensExcessMin"], m["fSensExcessMax"] = f"{min(exc):+.3f}", f"{max(exc):+.3f}"
    m["fSensRatioMin"], m["fSensRatioMax"] = f"{min(rat):.1f}", f"{max(rat):.1f}"
    m["fSensPosForm"] = str(sum(1 for s in sens if s["excess"] > 0 and s["p_perm"] < 0.05))
    m["fSensN"] = str(len(sens))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    ys = np.arange(len(sens))[::-1]
    axes[0].scatter([s["excess"] for s in sens], ys, color=[COL["D"] if s["default"] else COL["B"] for s in sens], zorder=3)
    axes[0].axvline(0, color=COL["grey"], ls=":"); axes[0].set_xlabel("form gap minus no-form baseline")
    axes[0].set_yticks(ys, [s["label"].replace("--", "–") for s in sens])
    axes[1].scatter(rat, ys, color=[COL["D"] if s["default"] else COL["B"] for s in sens], zorder=3)
    axes[1].axvline(1, color=COL["grey"], ls=":"); axes[1].set_xlabel(r"$\Pr(D\mid F)\,/\,\Pr(D\mid B)$")
    plt.tight_layout(); plt.savefig(FIG / "final_sensitivity.png"); plt.close()

    m.save()
    (GEN / "final_results.json").write_text(json.dumps(out, indent=1, default=float))
    print("final analysis written to", GEN)


if __name__ == "__main__":
    main()
