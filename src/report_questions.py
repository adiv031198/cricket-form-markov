"""Extra numbers for the assigned report questions (report Section 6).

  Q2  Sparse and zero-count transitions, and the effect of smoothing: how many cells of each count
      matrix are empty, how much add-alpha smoothing moves P-hat, and how the smoothing constant and
      the per-batter prior change the held-out log-loss.
  Q3  Effect sizes for the form tests: Cramer's V and the likelihood-ratio (G) test of equal rows,
      the risk ratio Pr(B|B)/Pr(B|F), and the form gap against its within-batter baseline.
  Q4  Order selection: log-likelihood, AIC and BIC of order-0, order-1 and order-2 chains fitted to
      the same transitions, and the likelihood-ratio test of order 1 against order 2.

Writes docs/report/generated/questions_numbers.tex, q_order.tex and q_smoothing.tex.
Run:  python src/report_questions.py        (after analysis.py, whose results it reads)
"""
import json

import numpy as np
from scipy import stats

import config as C
from analysis import chi2_rows_equal, transitions
from load_data import flatten_chains, innings_level, load_all
from methods import my_count_transitions, my_row_normalize, my_second_order_counts
from report_utils import GEN, Macros, tex_table, write_tex


def fmt_int(v):
    return f"{int(v):,}".replace(",", "{,}")


def p_tex(p):
    """A p-value for LaTeX: 3 significant digits, or a power of ten when tiny."""
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"{p / 10 ** e:.1f}\\times 10^{{{e}}}"
    return f"{p:.3f}"


# ------------------------------------------------------------------------------ Q4: order selection
def order_fits(seqs, k):
    """Fit chains of order 0, 1 and 2 to the same data: every triple h -> i -> j of transient states.
    Returns a list of dicts with log-likelihood, number of free parameters, AIC and BIC."""
    c = my_second_order_counts(seqs, k).astype(float)          # c[h, i, j]
    n = c.sum()
    nj = c.sum(axis=(0, 1))                                     # order 0: Pr(j)
    nij = c.sum(axis=0)                                         # order 1: Pr(j | i)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll0 = np.nansum(nj * np.log(nj / n))
        ll1 = np.nansum(nij * np.log(nij / nij.sum(1, keepdims=True)))
        ll2 = np.nansum(c * np.log(c / c.sum(2, keepdims=True)))
    out = []
    for order, ll, npar in ((0, ll0, k - 1), (1, ll1, k * (k - 1)), (2, ll2, k * k * (k - 1))):
        out.append(dict(order=order, ll=ll, k=npar, aic=2 * npar - 2 * ll, bic=npar * np.log(n) - 2 * ll))
    lr = 2 * (ll2 - ll1)
    df = k * (k - 1) ** 2
    return out, dict(n=int(n), lr=lr, df=df, p=stats.chi2.sf(lr, df))


# ------------------------------------------------------------------------------ Q5: hidden Markov model
#   Hidden form Z_t in {1..K} with transition matrix A (K x K) and start distribution s; the observed
#   innings state X_t in {F, S, B} has emission matrix E (K x 3), Pr(X_t = j | Z_t = z) = E_zj.
#   Scaled forward recursion:  a_1 = s * E[:, x_1],   a_t = (a_{t-1} A) * E[:, x_t],  normalised each step;
#   the log-likelihood is the sum of the logs of the normalising constants. Baum-Welch (EM) re-estimates
#   s, A and E from the forward-backward posteriors.
def hmm_sequences(chains):
    """Each chain's transient part (F/S/B states), one list per run of consecutive matches."""
    out = []
    for pid in chains:
        for c in chains[pid]:
            s = [x for x in c if x < 3]
            if len(s) >= 2:
                out.append(np.array(s, dtype=int))
    return out


def hmm_forward(x, s, A, E):
    T, K = len(x), len(s)
    alpha = np.zeros((T, K)); c = np.zeros(T)
    a = s * E[:, x[0]]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * E[:, x[t]]
        c[t] = a.sum(); alpha[t] = a / c[t]
    return alpha, c


def hmm_fit(seqs, K, rng, n_iter=300, tol=1e-7):
    """Baum-Welch for K hidden states and 3 symbols, shared by all sequences. Returns (s, A, E, logL)."""
    s = np.full(K, 1 / K)
    A = 0.8 * np.eye(K) + 0.2 / K
    E = rng.dirichlet(np.ones(3) * 5, size=K)
    prev = -np.inf
    for _ in range(n_iter):
        s_num, A_num, E_num, ll = np.zeros(K), np.zeros((K, K)), np.zeros((K, 3)), 0.0
        for x in seqs:
            alpha, c = hmm_forward(x, s, A, E)
            ll += np.log(c).sum()
            T = len(x)
            beta = np.ones((T, K))
            for t in range(T - 2, -1, -1):
                beta[t] = A @ (E[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
            gamma = alpha * beta
            s_num += gamma[0]
            for t in range(T - 1):
                A_num += np.outer(alpha[t], E[:, x[t + 1]] * beta[t + 1]) * A / c[t + 1]
            for t in range(T):
                E_num[:, x[t]] += gamma[t]
        s = s_num / s_num.sum()
        A = A_num / A_num.sum(1, keepdims=True)
        E = E_num / E_num.sum(1, keepdims=True)
        if ll - prev < tol:
            break
        prev = ll
    return s, A, E, ll


def hmm_one_step_log_loss(seqs, s, A, E):
    """Mean -log Pr(X_{t+1} | X_1..X_t) over every t >= 1: a filtered, look-ahead-free prediction."""
    losses = []
    for x in seqs:
        alpha, _ = hmm_forward(x, s, A, E)
        for t in range(len(x) - 1):
            pred = (alpha[t] @ A) @ E
            losses.append(-np.log(pred[x[t + 1]]))
    return float(np.mean(losses)), len(losses)


# ------------------------------------------------------------------------------ Q2: smoothing
def smoothed(counts, alpha):
    counts = np.asarray(counts, float) + alpha
    return counts / counts.sum(axis=1, keepdims=True)


def oos_log_loss(tr_chains, te_chains, alpha, prior):
    """Held-out log-loss of the Markov chain (add-alpha) and of the per-batter model (prior pseudo-counts)
    for task A (next state F/S/B) and task B (dropped or not). Same set-up as analysis.evaluate_models."""
    tr_a, tr_b = transitions(tr_chains)
    te_a, te_b = transitions(te_chains)
    te_pid = np.concatenate([[pid] * sum(len(c) - 1 for c in te_chains[pid]) for pid in te_chains])
    res = {}
    for task in ("A", "B"):
        if task == "A":
            k, ktr, kte = 3, tr_b < 3, te_b < 3
            ytr, yte = tr_b[ktr], te_b[kte]
        else:
            k, ktr, kte = 2, np.ones_like(tr_b, bool), np.ones_like(te_b, bool)
            ytr, yte = (tr_b == 3).astype(int), (te_b == 3).astype(int)
        xtr, xte = tr_a[ktr], te_a[kte]
        n = np.zeros((3, k)); np.add.at(n, (xtr, ytr), 1)
        P = smoothed(n, alpha)
        p_ind = smoothed(n.sum(0, keepdims=True), max(alpha, 1e-12))[0]
        with np.errstate(divide="ignore"):
            ll_markov = float(-np.log(P[xte, yte]).mean())
        own = {}
        for pid in tr_chains:
            b = np.array([x for c in tr_chains[pid] for x in c[1:]])
            yb = b[b < 3] if task == "A" else (b == 3).astype(int)
            cnt = np.bincount(yb, minlength=k).astype(float)
            own[pid] = (cnt + prior * p_ind) / (cnt.sum() + prior) if cnt.sum() + prior > 0 else p_ind
        probs = np.array([own.get(p, p_ind) for p in te_pid[kte]])
        with np.errstate(divide="ignore"):
            ll_batter = float(-np.log(probs[np.arange(len(yte)), yte]).mean())
        res[task] = dict(markov=ll_markov, batter=ll_batter, zero_train=int((n == 0).sum()))
    return res


def main():
    d = load_all()
    chains, apps = d["chains"], d["apps"]
    inn_seqs, ball_seqs = flatten_chains(chains), d["ball_seqs"]
    final = json.loads((GEN / "final_results.json").read_text())
    m = Macros("questions_numbers.tex")

    # ---------------- Q2: sparsity of the count matrices
    n_inn = my_count_transitions(inn_seqs, 3, 4)
    n_ball = my_count_transitions(ball_seqs, 6, 7)
    c2_inn = my_second_order_counts(inn_seqs, 3)
    c2_ball = my_second_order_counts(ball_seqs, 6)
    m["qZeroInn"], m["qCellsInn"], m["qMinCellInn"] = str(int((n_inn == 0).sum())), str(n_inn.size), fmt_int(n_inn.min())
    m["qZeroBall"], m["qCellsBall"], m["qMinCellBall"] = str(int((n_ball == 0).sum())), str(n_ball.size), fmt_int(n_ball.min())
    m["qZeroInnTwo"], m["qCellsInnTwo"] = str(int((c2_inn == 0).sum())), str(c2_inn.size)
    m["qZeroBallTwo"], m["qCellsBallTwo"] = str(int((c2_ball == 0).sum())), str(c2_ball.size)
    m["qMinRowBallTwo"] = fmt_int(c2_ball.sum(axis=2).min())
    # per-batter matrices: how sparse is one batter's 3 x 4 matrix?
    per = [my_count_transitions(chains[p], 3, 4) for p in chains]
    m["qBatterZeroShare"] = f"{100 * np.mean([(x == 0).any() for x in per]):.0f}\\%"
    m["qBatterMinRow"] = str(int(min(x.sum(axis=1).min() for x in per)))
    # how far add-alpha smoothing moves the pooled Chain I estimate
    P_mle = my_row_normalize(n_inn)
    m["qSmoothShift"] = f"{np.abs(smoothed(n_inn, 1.0) - P_mle).max():.4f}"
    print(f"Q2: zero cells inn {(n_inn == 0).sum()}/{n_inn.size}, ball {(n_ball == 0).sum()}/{n_ball.size}, "
          f"second-order ball {(c2_ball == 0).sum()}/{c2_ball.size}; add-one shifts P_inn by at most {np.abs(smoothed(n_inn, 1.0) - P_mle).max():.4f}")

    # held-out log-loss against the smoothing constant and the per-batter prior
    tr_top, tr_chains, _ = innings_level(apps, season_range=C.TRAIN_SEASONS)
    te_top, te_chains, _ = innings_level(apps, season_range=C.TEST_SEASONS, pool=set(tr_top.player_id))
    rows = []
    sweep = {}
    for alpha, prior in ((0.0, 20.0), (0.5, 20.0), (1.0, 20.0), (5.0, 20.0), (1.0, 0.0), (1.0, 5.0), (1.0, 50.0)):
        r = oos_log_loss(tr_chains, te_chains, alpha, prior)
        sweep[(alpha, prior)] = r
        def f(x):
            return "$\\infty$" if not np.isfinite(x) else f"{x:.4f}"
        label = ("(ours) " if (alpha, prior) == (C.SMOOTH_ALPHA, 20.0) else "")
        rows.append([f"{alpha:g}", f"{prior:g}", f(r["A"]["markov"]), f(r["A"]["batter"]), f(r["B"]["markov"]), f(r["B"]["batter"]), label.strip()])
        print(f"   alpha {alpha:g}, prior {prior:g}: A markov {r['A']['markov']:.4f} batter {r['A']['batter']:.4f} | "
              f"B markov {r['B']['markov']:.4f} batter {r['B']['batter']:.4f}")
    write_tex("q_smoothing.tex", tex_table(
        [r"$\alpha$ (add-$\alpha$)", "Per-batter prior", "Task A: Markov", "Task A: per-batter", "Task B: Markov", "Task B: per-batter", ""],
        rows, align="rrrrrrl",
        caption=r"Effect of smoothing on held-out log-loss (nats, 2022--2026; lower is better). $\alpha$ is added to every "
                r"count of the Markov chain, $\hat P_{ij}=(n_{ij}+\alpha)/(n_i+k\alpha)$; the per-batter prior is the number of "
                r"pseudo-counts that shrink each batter's distribution towards the pooled one. $\alpha=0$ is the unsmoothed MLE.",
        label="tab:qsmooth"))
    base = sweep[(1.0, 20.0)]
    mle = sweep[(0.0, 20.0)]
    m["qAlphaRangeA"] = f"{max(abs(sweep[(a, 20.0)]['A']['markov'] - base['A']['markov']) for a in (0.0, 0.5, 5.0)):.4f}"
    m["qAlphaRangeB"] = f"{max(abs(sweep[(a, 20.0)]['B']['markov'] - base['B']['markov']) for a in (0.0, 0.5, 5.0)):.4f}"
    m["qZeroTrainA"], m["qZeroTrainB"] = str(mle["A"]["zero_train"]), str(mle["B"]["zero_train"])
    m["qPriorZeroA"], m["qPriorFiftyA"] = f"{sweep[(1.0, 0.0)]['A']['batter']:.4f}", f"{sweep[(1.0, 50.0)]['A']['batter']:.4f}"
    m["qPriorZeroB"] = "\\infty" if not np.isfinite(sweep[(1.0, 0.0)]["B"]["batter"]) else f"{sweep[(1.0, 0.0)]['B']['batter']:.4f}"
    m["qPriorTwentyA"] = f"{base['A']['batter']:.4f}"

    # ---------------- Q3: effect sizes
    n3 = n_inn[:, :3]
    x2, df, p_chi = chi2_rows_equal(n3)
    N = n3.sum()
    E = n3.sum(1, keepdims=True) * n3.sum(0, keepdims=True) / N
    G = 2 * np.nansum(n3 * np.log(n3 / E))
    m["qCramerV"] = f"{np.sqrt(x2 / (N * (min(n3.shape) - 1))):.3f}"
    m["qGStat"], m["qGP"] = f"{G:.2f}", f"{stats.chi2.sf(G, df):.2f}"
    m["qNTrans"] = fmt_int(N)
    P3 = my_row_normalize(n3)
    m["qRiskRatioBig"] = f"{P3[2, 2] / P3[0, 2]:.3f}"
    rq1 = final["rq1"]
    m["qExcess"] = f"{rq1['gap'] - rq1['null_mean']:+.3f}"
    # Cohen's h for the drop probabilities after F and after B (RQ2 effect size)
    pF, pB = final["rq2"]["drop"][0], final["rq2"]["drop"][2]
    m["qCohenH"] = f"{2 * np.arcsin(np.sqrt(pF)) - 2 * np.arcsin(np.sqrt(pB)):.2f}"
    m["qRiskDiff"] = f"{pF - pB:.3f}"
    print(f"Q3: Cramer's V {np.sqrt(x2 / (N * (min(n3.shape) - 1))):.3f}, G = {G:.2f}, p = {stats.chi2.sf(G, df):.3f}, risk ratio {P3[2, 2] / P3[0, 2]:.3f}")

    # ---------------- Q4: order selection
    rows = []
    for name, seqs, k, tag in (("Chain I (innings)", inn_seqs, 3, "Inn"), ("Chain II (balls)", ball_seqs, 6, "Ball")):
        fits, lr = order_fits(seqs, k)
        best_aic = min(fits, key=lambda f: f["aic"])["order"]
        best_bic = min(fits, key=lambda f: f["bic"])["order"]
        for f in fits:
            mark = []
            if f["order"] == best_aic:
                mark.append("AIC")
            if f["order"] == best_bic:
                mark.append("BIC")
            rows.append([name if f["order"] == 0 else "", str(f["order"]), str(f["k"]), f"{f['ll']:,.1f}".replace(",", "{,}"),
                         f"{f['aic']:,.1f}".replace(",", "{,}"), f"{f['bic']:,.1f}".replace(",", "{,}"), ", ".join(mark)])
        m[f"q{tag}Triples"] = fmt_int(lr["n"])
        m[f"q{tag}LR"], m[f"q{tag}LRDf"], m[f"q{tag}LRP"] = f"{lr['lr']:.1f}", str(lr["df"]), p_tex(lr["p"])
        m[f"q{tag}BestAIC"], m[f"q{tag}BestBIC"] = str(best_aic), str(best_bic)
        d10 = {f["order"]: f for f in fits}
        m[f"q{tag}BicGapOneTwo"] = f"{d10[2]['bic'] - d10[1]['bic']:,.1f}".replace(",", "{,}")
        m[f"q{tag}AicGapOneTwo"] = f"{d10[2]['aic'] - d10[1]['aic']:,.1f}".replace(",", "{,}")
        m[f"q{tag}BicGapZeroOne"] = f"{d10[1]['bic'] - d10[0]['bic']:,.1f}".replace(",", "{,}")
        m[f"q{tag}AicGapZeroOne"] = f"{d10[1]['aic'] - d10[0]['aic']:,.1f}".replace(",", "{,}")
        print(f"Q4 {name}: n = {lr['n']}, LR = {lr['lr']:.1f} (df {lr['df']}, p = {lr['p']:.3g}); best AIC order {best_aic}, best BIC order {best_bic}")
        for f in fits:
            print(f"     order {f['order']}: logL {f['ll']:.1f}, params {f['k']}, AIC {f['aic']:.1f}, BIC {f['bic']:.1f}")
    write_tex("q_order.tex", tex_table(
        ["Chain", "Order", "Parameters", "Log-likelihood", "AIC", "BIC", "Selected by"], rows, align="lrrrrrl",
        caption=r"Order selection. Each chain is fitted with order 0 (independent draws), order 1 (Markov) and order 2 "
                r"(two innings or balls of memory) to the same transitions, every triple $h\to i\to j$ of transient states. "
                r"$\mathrm{AIC}=2p-2\log L$ and $\mathrm{BIC}=p\log n-2\log L$, with $p$ free parameters and $n$ transitions; lower is better.",
        label="tab:qorder"))

    # ---------------- Q5: a two-state hidden Markov model of form, fitted on 2008-21, scored on 2022-26
    rng = np.random.default_rng(C.SEED)
    tr_seqs, te_seqs = hmm_sequences(tr_chains), hmm_sequences(te_chains)
    n_obs = sum(len(x) for x in tr_seqs)
    marg = np.bincount(np.concatenate(tr_seqs), minlength=3) / n_obs
    s1, A1, E1 = np.ones(1), np.ones((1, 1)), marg[None, :]
    ll1 = sum(np.log(hmm_forward(x, s1, A1, E1)[1]).sum() for x in tr_seqs)
    best = max((hmm_fit(tr_seqs, 2, rng) for _ in range(5)), key=lambda f: f[3])
    s2, A2, E2, ll2 = best
    order = np.argsort(E2[:, 2])                      # state 0 = "cold" (fewer Big scores), 1 = "hot"
    s2, A2, E2 = s2[order], A2[np.ix_(order, order)], E2[order]
    bic1, bic2 = 2 * np.log(n_obs) - 2 * ll1, 9 * np.log(n_obs) - 2 * ll2
    te1, n_te = hmm_one_step_log_loss(te_seqs, s1, A1, E1)
    te2, _ = hmm_one_step_log_loss(te_seqs, s2, A2, E2)
    ntr = np.zeros((3, 3))
    for x in tr_seqs:
        np.add.at(ntr, (x[:-1], x[1:]), 1)
    Pm = smoothed(ntr, C.SMOOTH_ALPHA)
    tem = float(np.mean([-np.log(Pm[a, b]) for x in te_seqs for a, b in zip(x[:-1], x[1:])]))
    print(f"Q5 HMM: E(cold) = {E2[0].round(3)}, E(hot) = {E2[1].round(3)}, A diag = {np.diag(A2).round(3)}, "
          f"BIC K=1 {bic1:.1f}, K=2 {bic2:.1f}; held-out one-step log-loss K=1 {te1:.4f}, K=2 {te2:.4f}, Markov {tem:.4f} (n = {n_te})")
    m["qHmmBigCold"], m["qHmmBigHot"] = f"{E2[0, 2]:.3f}", f"{E2[1, 2]:.3f}"
    m["qHmmFailCold"], m["qHmmFailHot"] = f"{E2[0, 0]:.3f}", f"{E2[1, 0]:.3f}"
    m["qHmmStayCold"], m["qHmmStayHot"] = f"{A2[0, 0]:.3f}", f"{A2[1, 1]:.3f}"
    m["qHmmBicOne"], m["qHmmBicTwo"] = f"{bic1:,.1f}".replace(",", "{,}"), f"{bic2:,.1f}".replace(",", "{,}")
    m["qHmmLLOne"], m["qHmmLLTwo"], m["qHmmLLMarkov"] = f"{te1:.4f}", f"{te2:.4f}", f"{tem:.4f}"
    m["qHmmNTest"], m["qHmmNTrain"] = fmt_int(n_te), fmt_int(n_obs)

    m.save()
    print("report-question numbers written to", GEN)


if __name__ == "__main__":
    main()
