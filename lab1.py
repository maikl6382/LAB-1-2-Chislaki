#!/usr/bin/env python3

import math
import os
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab1_core import *  # noqa: F401,F403

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10


def w(name, text):
    if text.endswith(" \\\\\n"):
        text = text[: -len(" \\\\\n")] + "\n"
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        f.write(text)


def row(*cells):
    return " & ".join(str(c) for c in cells) + r" \\" + "\n"


MACROS = {}


def macro(name, value):
    MACROS[name] = value


# ------------------------------------------------------------------ вспомогательное
def bench(f, *args, budget=0.4):
    t0 = time.perf_counter()
    f(*args)
    t1 = time.perf_counter() - t0
    if t1 >= budget:
        return t1
    n = max(1, int(budget / max(t1, 1e-9)))
    n = min(n, 200000)
    best = float("inf")
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n):
            f(*args)
        best = min(best, (time.perf_counter() - t0) / n)
    return best


def fmt_t(t):
    if t < 1e-5:
        return r"\(<0.00001\)"
    if t < 0.01:
        return rf"\({t:.5f}\)"
    if t < 10:
        return rf"\({t:.3f}\)"
    return rf"\({t:.1f}\)"


def sci(x):
    e = int(math.floor(math.log10(x)))
    m = round(x / 10**e, 1)
    if m >= 10:  
        m, e = m / 10, e + 1
    return rf"{m:.1f}\cdot 10^{{{e}}}"


def human(t):
    if t < 120:
        return f"{t:.0f} с"
    if t < 7200:
        return f"{t/60:.0f} мин"
    if t < 2 * 86400:
        return f"{t/3600:.0f} ч"
    if t < 2 * 365 * 86400:
        return f"{t/86400:.0f} сут."
    return f"{t/(365*86400):.1e} лет".replace("e+0", "e").replace("e+", r"\cdot10^{") + ("}" if "cdot" in f"{t/(365*86400):.1e}".replace("e+", r"\cdot") else "")


def human_years(t):
    y = t / (365 * 86400)
    if y < 1e3:
        return f"{y:.0f} лет"
    e = int(math.floor(math.log10(y)))
    return rf"\(\approx 10^{{{e}}}\) лет"


def est_fmt(t):
    """компактная оценка времени для таблицы: ≈95 с*, ≈3 ч*, ≈300 лет*"""
    if t < 120:
        v = rf"{t:.0f} с"
    elif t < 7200:
        v = rf"{t/60:.0f} мин"
    elif t < 2 * 86400:
        v = rf"{t/3600:.0f} ч"
    elif t < 2 * 365 * 86400:
        v = rf"{t/86400:.0f} сут."
    else:
        y = t / (365 * 86400)
        v = rf"{y:.0f} лет" if y < 1e3 else rf"10^{{{int(math.floor(math.log10(y)))}}} лет"
    return rf"\(\approx\){v}\(^{{*}}\)" if "^" not in v else rf"\(\approx {v}^{{*}}\)"


def human2(t):
    return human_years(t) if t >= 2 * 365 * 86400 else human(t)


# =================================================================== 1. проверка
def section_check():
    # проверочная таблица: три реализации
    pts = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
    s = ""
    ref = [2, 0, 1, 1, 1]  # значения N из таблицы методички (для сравнения)
    for p, rf_ in zip(pts, ref):
        r = (count_naive(*p), count_fastpow(*p), count_iter(*p))
        assert len(set(r)) == 1
        s += row(*p, *r, rf_)
    w("t_check.tex", s)
    # массовая проверка: все (a,b,c), b <= 40
    tot = 0
    for b in range(2, 41):
        for a in range(b):
            for c in range(b):
                r = (count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c), N(a, b, c))
                assert len(set(r)) == 1, (a, b, c, r)
                tot += 1
    macro("checkedPoints", tot)


# =================================================================== 2. замеры, полный диапазон
def section_full_timing():
    bs = [100, 300, 1000, 3000, 10000]
    T = {"naive": [], "fast": [], "iter": []}
    for b in bs:
        assert count_naive(2, b, 1) == count_fastpow(2, b, 1) == count_iter(2, b, 1)
        T["naive"].append(bench(count_naive, 2, b, 1))
        T["fast"].append(bench(count_fastpow, 2, b, 1))
        T["iter"].append(bench(count_iter, 2, b, 1))
    s = ""
    for i, b in enumerate(bs):
        bb = r"10^4" if b == 10000 else str(b)
        s += row(rf"\({bb}\)", fmt_t(T["naive"][i]), fmt_t(T["fast"][i]), fmt_t(T["iter"][i]))
    w("t_full.tex", s)
    lb = np.log(bs)
    sl = {k: float(np.polyfit(lb, np.log(v), 1)[0]) for k, v in T.items()}
    macro("slopeNaive", f"{sl['naive']:.2f}")
    macro("slopeFast", f"{sl['fast']:.2f}")
    macro("slopeIter", f"{sl['iter']:.2f}")
    ratio = T["naive"][-1] / T["iter"][-1]
    macro("ratioNaiveIter", f"{ratio:.0f}")
    macro("ratioNaiveFast", f"{T['naive'][-1] / T['fast'][-1]:.0f}")
    macro("ratioFastIter", f"{T['fast'][-1] / T['iter'][-1]:.1f}")
    ext = T["naive"][-1] * (1e5 / 1e4) ** 2
    macro("extrapNaive", f"{ext:.0f}")
    macro("extrapNaiveMin", f"{ext/60:.1f}")
    macro("naiveTenFour", f"{T['naive'][-1]:.2f}")
    macro("tNaiveMul", f"{T['naive'][-1] / (1e4 * (1e4 - 1) / 2) * 1e9:.0f}")  # нс на умножение
    # график
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bx = np.array(bs, float)
    ref = {
        "naive": (bx**2, r"$O(b^2)$", "tab:red"),
        "fast": (bx * np.log2(bx), r"$O(b\log b)$", "tab:blue"),
        "iter": (bx, r"$O(b)$", "tab:green"),
    }
    names = {"naive": "count_naive", "fast": "count_fastpow", "iter": "count_iter"}
    for k in ("naive", "fast", "iter"):
        ax.loglog(bx, T[k], "o-", color=ref[k][2], label=f"{names[k]} (наклон {sl[k]:.2f})")
        th = ref[k][0] / ref[k][0][-1] * T[k][-1]
        ax.loglog(bx, th, "--", color=ref[k][2], alpha=0.7, label=f"теория {ref[k][1]}")
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "graphicvl.pdf"))
    plt.close(fig)


# =================================================================== 3. задание 7.2
A3, B4 = (2, 3, 5), (7, 11, 13, 17)


def section_task1_2():
    rows = [(a, b, c, N(a, b, c), N(a, b, (c + 1) % b)) for a in A3 for b in B4 for c in range(b)]
    # приложение: компактные таблицы (по блоку на пару (a,b), столбцы = c)
    s = ""
    for a in A3:
        for b in B4:
            vs = {k: [] for k in ("N", "c1", "a-1", "a+1", "b-1", "b+1")}
            for c in range(b):
                p = (a, b, c)
                d = {name: N(*p2) for name, p2 in perturbations(p)}
                vs["N"].append(N(*p)); vs["c1"].append(N(a, b, (c + 1) % b))
                for k in ("a-1", "a+1", "b-1", "b+1"):
                    vs[k].append(d[k])
            s += "\\noindent\\begin{tabular}{l|" + "c" * b + "}\n"
            s += rf"\multicolumn{{{b+1}}}{{l}}{{\(a={a},\ b={b}\)}} \\" + "\n\\hline\n"
            s += "\\(c\\) & " + " & ".join(map(str, range(b))) + " \\\\\n"
            lab = {"N": r"\(N(c)\)", "c1": r"\(N(c{+}1)\)", "a-1": r"\(N(a{-}1)\)", "a+1": r"\(N(a{+}1)\)", "b-1": r"\(N(b{-}1)\)", "b+1": r"\(N(b{+}1)\)"}
            for k in ("N", "c1", "a-1", "a+1", "b-1", "b+1"):
                s += lab[k] + " & " + " & ".join(map(str, vs[k])) + " \\\\\n"
            s += "\\end{tabular}\\par\\smallskip\n"
    w("app_task.tex", s)
    rows = [(a, b, c, N(a, b, c), N(a, b, (c + 1) % b)) for a in A3 for b in B4 for c in range(b)]
    # основные скачки (c >= 1, различные пары (a,b))
    cand = sorted([r for r in rows if r[2] >= 1], key=lambda r: (-abs(r[3] - r[4]), r[0], r[1], r[2]))
    seen, pick = set(), []
    for r in cand:
        if (r[0], r[1]) in seen:
            continue
        seen.add((r[0], r[1]))
        pick.append(r)
        if len(pick) == 6:
            break
    s = "".join(row(a, b, c, n1, (c + 1) % b, n2) for a, b, c, n1, n2 in pick)
    w("t_task1_jumps.tex", s)
    jumps = sum(1 for r in rows if r[3] != r[4])
    macro("taskOneJumps", jumps)
    macro("taskOneRows", len(rows))

    # сводка: доля точек, где N изменилось, для каждого типа возмущения
    s = ""
    for a in A3:
        for b in B4:
            share = {"a": [0, 0], "c": [0, 0], "b": [0, 0]}
            for c in range(b):
                p = (a, b, c)
                for name, p2 in perturbations(p):
                    t = name[0]
                    share[t][1] += 1
                    share[t][0] += N(*p2) != N(*p)
            s += row(a, b, *[f"{share[t][0]}/{share[t][1]}" for t in "acb"])
    w("t_task2_share.tex", s)

    # средняя S по типу возмущения и доля точек, где максимум достигается на данном типе
    def stats(points):
        sumS = {"a": 0.0, "c": 0.0, "b": 0.0}
        cnt = {"a": 0, "c": 0, "b": 0}
        arg = {"a": 0, "c": 0, "b": 0, "-": 0}
        for p in points:
            k, who = kappa_lab(N, p)
            arg[who[0] if k > 0 else "-"] += 1
            for name, p2 in perturbations(p):
                sv = sens(N, p, p2)
                if sv is None:
                    continue
                sumS[name[0]] += sv
                cnt[name[0]] += 1
        n = len(points)
        return {t: sumS[t] / cnt[t] for t in "acb"}, {t: arg[t] / n for t in "acb-"}

    P1 = [(a, b, c) for a in A3 for b in B4 for c in range(b)]
    P2 = [(a, b, c) for b in range(2, 51) for a in range(b) for c in range(b)]
    m1, a1 = stats(P1)
    m2, a2 = stats(P2)
    s = row(r"144 точки из п.~1 (\(a\in\{2,3,5\}\), \(b\in\{7,11,13,17\}\))", *[f"{m1[t]:.1f}" for t in "acb"], *[f"{100*a1[t]:.0f}\\%" for t in "acb"])
    s += row(r"все точки \(b\le 50\) (42\,924)", *[f"{m2[t]:.1f}" for t in "acb"], *[f"{100*a2[t]:.0f}\\%" for t in "acb"])
    w("t_task2_S.tex", s)


# =================================================================== 4. задания 3-5
def section_task3_5():
    pts = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (3, 11, 2), (5, 16, 5), (5, 16, 4), (3, 10, 3), (3, 10, 2), (0, 7, 1), (2, 15, 4)]
    s, res = "", []
    for p in pts:
        k, who = kappa_lab(N, p)
        res.append((p, N(*p), k, who))
        s += row(*p, N(*p), f"{k:.2f}".rstrip("0").rstrip("."), f"\\(\\mathrm{{{who.replace('-', '-')}}}\\)")
    w("t_task3.tex", s)
    best = max(res, key=lambda r: r[2])
    macro("kapMaxPt", f"({best[0][0]},\\,{best[0][1]},\\,{best[0][2]})")
    macro("kapMaxVal", f"{best[2]:.0f}")
    pos = [r[2] for r in res if r[1] > 0]
    zer = [r[2] for r in res if r[1] == 0]
    macro("kapMeanPos", f"{np.mean(pos):.1f}")
    macro("kapMeanZero", f"{np.mean(zer):.1f}")
    macro("kapNPos", len(pos))
    macro("kapNZero", len(zer))

    # задание 4
    chosen = [((2, 7, 3), "c+1"), ((5, 16, 4), "b+1"), ((3, 10, 2), "a-1")]
    s = ""
    for p, which in chosen:
        p2 = dict(perturbations(p))[which]
        sv = sens(N, p, p2)
        assert N(*p) == 0 and N(*p2) > 0
        s += row(f"\\({p}\\)".replace("(", "(").replace(")", ")"), f"\\({p2}\\)", N(*p), N(*p2), f"{sv:.0f}")
    w("t_task4.tex", s)

    # задание 5: b <= 50
    tot = n0 = n2 = 0
    hist = {}
    best = (-1.0, [], "")
    stable = []
    unstable_by_b = {}
    for b in range(2, 51):
        u_any = u_a = u_c = u_b = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                n = N(*p)
                tot += 1
                hist[n] = hist.get(n, 0) + 1
                n0 += n == 0
                n2 += n >= 2
                k, who = kappa_lab(N, p)
                if k > best[0] + 1e-12:
                    best = (k, [p], who)
                elif abs(k - best[0]) < 1e-12:
                    best[1].append(p)
                if k == 0:
                    stable.append(p)
                ch = {"a": False, "c": False, "b": False}
                for name, p2 in perturbations(p):
                    if N(*p2) != n:
                        ch[name[0]] = True
                u_any += any(ch.values())
                u_a += ch["a"]
                u_c += ch["c"]
                u_b += ch["b"]
        unstable_by_b[b] = tuple(x / (b * b) for x in (u_any, u_a, u_c, u_b))
    macro("studyTotal", f"{tot:,}".replace(",", r"\,"))
    macro("studyZero", f"{n0:,}".replace(",", r"\,"))
    macro("studyZeroPct", f"{100*n0/tot:.1f}")
    macro("studyTwo", f"{n2:,}".replace(",", r"\,"))
    macro("studyTwoPct", f"{100*n2/tot:.1f}")
    macro("studyKmax", f"{best[0]:.0f}")
    macro("studyKmaxN", len(best[1]))
    macro("studyKmaxPts", ", ".join(f"\\(({a},\\,{b},\\,{c})\\)" for a, b, c in best[1]))
    macro("studyKmaxNval", N(*best[1][0]))
    macro("studyKmaxWho", best[2])
    macro("studyStable", f"{len(stable):,}".replace(",", r"\,"))
    macro("studyStablePct", f"{100*len(stable)/tot:.1f}")
    macro("studyNmax", max(hist))
    # гистограмма
    xs = sorted(hist)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(xs, [hist[x] for x in xs], color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel("N(a, b, c)")
    ax.set_ylabel("число точек (лог. шкала)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_hist.pdf"))
    plt.close(fig)
    # доля точек с dN != 0
    bs = sorted(unstable_by_b)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(bs, [unstable_by_b[b][0] for b in bs], "k-o", ms=3, label="хотя бы одно из 6 возмущений")
    ax.plot(bs, [unstable_by_b[b][1] for b in bs], "--", label="a ± 1")
    ax.plot(bs, [unstable_by_b[b][2] for b in bs], "--", label="c ± 1")
    ax.plot(bs, [unstable_by_b[b][3] for b in bs], "--", label="b ± 1")
    ax.set_xlabel("b")
    ax.set_ylabel("доля точек с ΔN ≠ 0")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_unstable.pdf"))
    plt.close(fig)
    macro("unstableMin", f"{100*min(unstable_by_b[b][0] for b in bs if b>=20):.0f}")
    macro("unstableMax", f"{100*max(unstable_by_b[b][0] for b in bs if b>=20):.0f}")
    macro("unstableAtFifty", f"{100*unstable_by_b[50][0]:.0f}")


# =================================================================== 5. разреженная модель
def section_sparse():
    # 8.3.1: совпадение
    checked = 0
    for b in (2, 10, 100, 499, 500, 501, 1000, 5000):
        for a, c in ((2, 1), (3, 4), (7, 0), (0, 0), (1, 1), (b - 1, 1)):
            a %= b
            c %= b
            r = (count_sp_naive(a, b, c), count_sp_fastpow(a, b, c), count_sp_iter(a, b, c))
            assert len(set(r)) == 1, (a, b, c, r)
            checked += 1
    s = ""
    for b, a in ((1000, 2), (1000, 3), (10000, 7), (100000, 3), (100000, 2)):
        ys = Y(b)
        for c in (1, pow(a, ys[3], b)):
            r = (count_sp_naive(a, b, c), count_sp_fastpow(a, b, c), count_sp_iter(a, b, c))
            assert len(set(r)) == 1
            checked += 1
            s += row(a, rf"\({b}\)" if b < 10**4 else rf"\({b}\)", c, *r)
    w("t_sp_check.tex", s)
    macro("spChecked", checked)

    # 8.3.2: время
    bs = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    a, c = 3, 1
    const = {"naive": None, "iter": None}
    res = {"naive": [], "fast": [], "iter": []}
    s = ""
    for b in bs:
        ys = Y(b)
        units_naive = sum(ys)
        cells = []
        for key, fn, units in (("naive", count_sp_naive, units_naive), ("fast", count_sp_fastpow, None), ("iter", count_sp_iter, b)):
            if key != "fast" and const[key] is not None and const[key] * units > 60:
                est = const[key] * units
                res[key].append((est, False))
                cells.append(est_fmt(est))
                continue
            t = bench(fn, a, b, c, budget=0.2)
            res[key].append((t, True))
            if key != "fast":
                const[key] = t / units
            cells.append(fmt_t(t))
        e = int(round(math.log10(b)))
        s += row(rf"\(10^{{{e}}}\)", *cells)
    w("t_sp_time.tex", s)
    macro("tMulNs", f"{const['naive']*1e9:.0f}")
    macro("tStepNs", f"{const['iter']*1e9:.0f}")
    # график
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cols = {"naive": "tab:red", "fast": "tab:blue", "iter": "tab:green"}
    nm = {"naive": "count_sp_naive", "fast": "count_sp_fastpow", "iter": "count_sp_iter"}
    for k in ("naive", "fast", "iter"):
        xs = [b for b in bs]
        ys_ = [t for t, _ in res[k]]
        ax.loglog(xs, ys_, "-", color=cols[k], label=nm[k])
        meas = [(b, t) for b, (t, m) in zip(bs, res[k]) if m]
        est = [(b, t) for b, (t, m) in zip(bs, res[k]) if not m]
        ax.loglog([x for x, _ in meas], [y for _, y in meas], "o", color=cols[k])
        if est:
            ax.loglog([x for x, _ in est], [y for _, y in est], "o", mfc="none", color=cols[k])
    ax.axhline(60, color="gray", ls=":", label="порог 60 с")
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_sparse_time.pdf"))
    plt.close(fig)

    # 8.3.3: kappa
    s = ""
    for b in (10**6, 10**9, 10**12):
        ys = Y(b)
        e = int(round(math.log10(b)))
        for a in (3, 7):
            for c in (1, pow(a, ys[1 if a == 3 else 250], b)):
                p = (a, b, c)
                k, who = kappa_lab(N_sp, p)
                s += row(rf"\(10^{{{e}}}\)", a, c, N_sp(*p), f"\\({sci(k)}\\)" if k >= 10 else f"{k:.0f}", rf"\(\mathrm{{{who}}}\)", ("1" if abs(k/b-1) < 1e-9 else rf"\(10^{{{int(round(math.log10(k/b)))}}}\)") if k else "0")
    w("t_sp_kappa.tex", s)

    # 8.3.4: b = 10^12, c = 1
    b = 10**12
    random.seed(1)
    sample = random.sample(range(b), 300)
    vals = [N_sp(a, b, 1) for a in sample]
    macro("spRandomN", len(sample))
    macro("spRandomOne", sum(v == 1 for v in vals))
    s = ""
    for label, a in (("0", 0), ("1", 1), ("2", 2), ("3", 3), ("7", 7), (r"10^{12}-1", b - 1)):
        s += row(rf"\({label}\)", N_sp(a, b, 1))
    w("t_sp_b12.tex", s)


# =================================================================== запуск
if __name__ == "__main__":
    t0 = time.time()
    for fn in (section_check, section_full_timing, section_task1_2, section_task3_5, section_sparse):
        t = time.time()
        fn()
        print(f"{fn.__name__}: {time.time()-t:.1f} s", flush=True)
    w("macros.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MACROS.items()))
    print("готово за", round(time.time() - t0, 1), "с")
