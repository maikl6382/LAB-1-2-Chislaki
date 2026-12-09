#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа 2.
Запуск: python lab2.py
Результат: report.tex, figs/*.png, results_*.csv
"""

import math
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)

# ----------------------------- функции -----------------------------
def f1(x): return x
def f2(x): return -x
def f3(x): return (x - 0.37) ** 2
def f4(x): return abs(x - 0.37)
def f5(x): return (x - 0.37) ** 4
def f6(x): return (max(abs(x - 0.37) - 0.4, 0.0)) ** 2
def f0(x): return 1.0
def f_bound(x): return (x - 2.0) ** 2

def g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)

FUNCS = {1: f1, 2: f2, 3: f3, 4: f4, 5: f5, 6: f6}

# ----------------------------- кэш и счётчик -----------------------------
def eval_cached(f, cache, cnt, x):
    x = float(x)
    if x not in cache:
        cache[x] = f(x)
        cnt[0] += 1
    return cache[x]

def fmt(x, nd=8):
    if x is None:
        return "--"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f"{x:.{nd}g}"

# ----------------------------- методы -----------------------------
def grid_search(f, a, b, eps=None, budget=None):
    if eps is not None:
        n = int(math.ceil((b - a) / (2.0 * eps))) + 1
        if n > 100000:
            return dict(method="grid", a=a, b=b, x_hat=(a+b)/2,
                        f_hat=float("nan"), L_final=b-a, iterations=0,
                        Nf=n, stop="limit", hist=[])
    else:
        n = max(3, int(budget) - 1)  # резерв под финальную точку
        if n > budget:
            n = budget
    xs = np.linspace(a, b, n)
    vals = [f(float(x)) for x in xs]
    i = int(np.argmin(vals))
    a_final = float(xs[max(0, i - 1)])
    b_final = float(xs[min(n - 1, i + 1)])
    xhat = 0.5 * (a_final + b_final)
    cache = dict(zip(map(float, xs), vals))
    cnt = n
    if xhat not in cache:
        cache[xhat] = f(xhat)
        cnt += 1
    return dict(method="grid", a=a_final, b=b_final, x_hat=xhat,
                f_hat=cache[xhat], L_final=b_final-a_final, iterations=n-1,
                Nf=cnt, stop="budget" if budget is not None else "interval",
                hist=[])

def dichotomy(f, a, b, eps=None, budget=None, delta=1e-6, max_iter=100000):
    cache, cnt = {}, [0]
    def F(x): return eval_cached(f, cache, cnt, x)
    F(a); F(b)
    hist, k = [], 0
    stop = None
    while k < max_iter:
        L = b - a
        if eps is not None and L <= 2.0 * eps:
            stop = "interval"; break
        if L <= 1e-14:
            stop = "rounding"; break
        c = 0.5 * (a + b) - 0.5 * delta
        d = 0.5 * (a + b) + 0.5 * delta
        if budget is not None:
            need = int(c not in cache) + int(d not in cache)
            reserve = int((0.5*(a+b)) not in cache)
            if cnt[0] + need + reserve > budget:
                stop = "budget"; break
        fc, fd = F(c), F(d)
        if fc <= fd:
            b = d
        else:
            a = c
        k += 1
        hist.append((k, a, b, b-a))
    xhat = 0.5 * (a + b)
    if budget is None or cnt[0] < budget:
        fhat = F(xhat)
    else:
        fhat = cache.get(xhat, float("nan"))
    return dict(method="dichotomy", a=a, b=b, x_hat=xhat, f_hat=fhat,
                L_final=b-a, iterations=k, Nf=cnt[0],
                stop=stop if stop else "max_iter", hist=hist)

def golden(f, a, b, eps=None, budget=None, max_iter=100000):
    cache, cnt = {}, [0]
    def F(x): return eval_cached(f, cache, cnt, x)
    F(a); F(b)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = F(c), F(d)
    hist, k = [], 0
    stop = None
    while k < max_iter:
        L = b - a
        if eps is not None and L <= 2.0 * eps:
            stop = "interval"; break
        if L <= 1e-14:
            stop = "rounding"; break
        if fc <= fd:
            newx = b - gr * (b - a)
        else:
            newx = a + gr * (b - a)
        if budget is not None:
            need = int(newx not in cache)
            reserve = int((0.5*(a+b)) not in cache)
            if cnt[0] + need + reserve > budget:
                stop = "budget"; break
        if fc <= fd:
            b = d; d = c; fd = fc
            c = b - gr * (b - a); fc = F(c)
        else:
            a = c; c = d; fc = fd
            d = a + gr * (b - a); fd = F(d)
        k += 1
        hist.append((k, a, b, b-a))
    xhat = 0.5 * (a + b)
    if budget is None or cnt[0] < budget:
        fhat = F(xhat)
    else:
        fhat = cache.get(xhat, float("nan"))
    return dict(method="golden", a=a, b=b, x_hat=xhat, f_hat=fhat,
                L_final=b-a, iterations=k, Nf=cnt[0],
                stop=stop if stop else "max_iter", hist=hist)

def fibonacci(f, a, b, eps=None, budget=None, max_iter=100000):
    cache, cnt = {}, [0]
    def F(x): return eval_cached(f, cache, cnt, x)
    F(a); F(b)
    L0 = b - a
    target = 2.0 * eps if eps is not None else 1e-6
    Fs = [0, 1]
    while Fs[-1] < L0 / target and len(Fs) < 100:
        Fs.append(Fs[-1] + Fs[-2])
    n = len(Fs) - 1
    if n < 4:
        Fs = [0, 1, 1, 2, 3]
        n = 4
    c = a + Fs[n-2] / Fs[n] * (b - a)
    d = a + Fs[n-1] / Fs[n] * (b - a)
    fc, fd = F(c), F(d)
    hist, k = [], 0
    idx = n - 1
    stop = None
    while idx >= 2 and k < max_iter:
        L = b - a
        if eps is not None and L <= 2.0 * eps:
            stop = "interval"; break
        if L <= 1e-14:
            stop = "rounding"; break
        if fc <= fd:
            newx = a + Fs[idx-2] / Fs[idx] * (d - a)
        else:
            newx = a + Fs[idx-1] / Fs[idx] * (b - a)
        if budget is not None:
            need = int(newx not in cache)
            reserve = int((0.5*(a+b)) not in cache)
            if cnt[0] + need + reserve > budget:
                stop = "budget"; break
        if fc <= fd:
            b = d; d = c; fd = fc
            c = a + Fs[idx-2] / Fs[idx] * (b - a)
            fc = F(c)
        else:
            a = c; c = d; fc = fd
            d = a + Fs[idx-1] / Fs[idx] * (b - a)
            fd = F(d)
        k += 1
        idx -= 1
        hist.append((k, a, b, b-a))
    if idx < 2 and stop is None:
        stop = "interval" if eps is not None else "fib_done"
    xhat = 0.5 * (a + b)
    if budget is None or cnt[0] < budget:
        fhat = F(xhat)
    else:
        fhat = cache.get(xhat, float("nan"))
    return dict(method="fibonacci", a=a, b=b, x_hat=xhat, f_hat=fhat,
                L_final=b-a, iterations=k, Nf=cnt[0],
                stop=stop if stop else "max_iter", hist=hist)

def brent(f, a, b, eps, budget=None, max_iter=100000):
    cache, cnt = {}, [0]
    def F(x): return eval_cached(f, cache, cnt, x)
    F(a); F(b)
    gr = (3.0 - math.sqrt(5.0)) / 2.0
    x = w = v = a + gr * (b - a)
    fx = fw = fv = F(x)
    d = e = 0.0
    hist, k = [], 0
    stop = None
    while k < max_iter:
        m = 0.5 * (a + b)
        tol = eps
        if abs(b - a) <= 2.0 * tol:
            stop = "interval"; break
        if abs(b - a) <= 1e-14:
            stop = "rounding"; break
        g = e; e = d
        step = "golden"
        if abs(g) > tol:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0:
                p = -p
            q = abs(q)
            if abs(p) < abs(q * g / 2.0) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if u - a < tol or b - u < tol:
                    d = tol if x < m else -tol
                step = "parabola"
            else:
                e = (a - x) if x > m else (b - x)
                d = gr * e
        else:
            e = (a - x) if x > m else (b - x)
            d = gr * e
        if budget is not None and cnt[0] + 1 > budget:
            stop = "budget"; break
        u = x + d
        fu = F(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, w = w, u
                fv, fw = fw, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        k += 1
        hist.append((k, a, b, b-a, step))
    xhat = x
    fhat = F(xhat)
    return dict(method="brent", a=a, b=b, x_hat=xhat, f_hat=fhat,
                L_final=b-a, iterations=k, Nf=cnt[0],
                stop=stop if stop else "max_iter", hist=hist)

def run_method(method, f, a, b, eps=None, budget=None):
    if method == "grid":
        return grid_search(f, a, b, eps=eps, budget=budget)
    if method == "dichotomy":
        return dichotomy(f, a, b, eps=eps, budget=budget)
    if method == "golden":
        return golden(f, a, b, eps=eps, budget=budget)
    if method == "fibonacci":
        return fibonacci(f, a, b, eps=eps, budget=budget)
    if method == "brent":
        return brent(f, a, b, eps=eps, budget=budget)
    raise ValueError(method)

# ----------------------------- ошибки -----------------------------
def exact_errors(fid, x):
    c, r = 0.37, 0.4
    if fid == 0:
        return 0.0, 0.0
    if fid == 1:
        return abs(x + 2.0), x + 2.0
    if fid == 2:
        return abs(x - 2.0), 2.0 - x
    if fid == 3:
        return abs(x - c), (x - c) ** 2
    if fid == 4:
        return abs(x - c), abs(x - c)
    if fid == 5:
        return abs(x - c), (x - c) ** 4
    if fid == 6:
        dist = max(abs(x - c) - r, 0.0)
        return dist, dist ** 2
    if fid == 7:  # (x-2)^2
        return abs(x - 2.0), (x - 2.0) ** 2
    raise ValueError(fid)

# ----------------------------- LaTeX helper -----------------------------
def latex_table(header, rows, caption, label, colspec=None):
    if colspec is None:
        colspec = "c" * len(header)
    s = "\\begin{table}[H]\n\\centering\n"
    s += "\\caption{" + caption + "}\n"
    s += "\\label{" + label + "}\n"
    s += "\\begin{tabular}{" + colspec + "}\n\\toprule\n"
    s += " & ".join(header) + " \\\\\n\\midrule\n"
    for row in rows:
        s += " & ".join(str(v) for v in row) + " \\\\\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    return s

# ----------------------------- вычисления -----------------------------
results = []
methods = ["grid", "dichotomy", "golden", "fibonacci"]

# Задание 3: история интервалов на f3
task3 = {}
for method in ["dichotomy", "golden", "fibonacci"]:
    res = run_method(method, f3, -2.0, 2.0, eps=1e-6)
    task3[method] = res

# графики L_k и r_k
plt.figure(figsize=(7, 4))
for method, res in task3.items():
    Ls = [h[3] for h in res["hist"]]
    if Ls:
        plt.semilogy(range(1, len(Ls) + 1), Ls, label=method)
plt.xlabel("k")
plt.ylabel("L_k")
plt.grid(True, which="both", ls=":")
plt.legend()
plt.tight_layout()
plt.savefig("figs/task3_L.png", dpi=200)
plt.close()

plt.figure(figsize=(7, 4))
for method, res in task3.items():
    Ls = [h[3] for h in res["hist"]]
    rs = [Ls[i+1] / Ls[i] for i in range(len(Ls)-1) if Ls[i] != 0]
    if rs:
        plt.plot(range(2, len(rs) + 2), rs, label=method)
plt.xlabel("k")
plt.ylabel("L_{k+1}/L_k")
plt.grid(True, ls=":")
plt.legend()
plt.tight_layout()
plt.savefig("figs/task3_r.png", dpi=200)
plt.close()

# Задание 4: точность
task4_eps_rows = []
for fid in range(1, 7):
    f = FUNCS[fid]
    for method in methods:
        for eps in [1e-2, 1e-4, 1e-6]:
            res = run_method(method, f, -2.0, 2.0, eps=eps)
            ex, ef = exact_errors(fid, res["x_hat"])
            task4_eps_rows.append([
                fid, method, fmt(eps), res["Nf"], fmt(res["L_final"]),
                fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"]
            ])

# f0 и граничный минимум
task4_special_rows = []
for fid, f, name in [(0, f0, "f_0=1"), (7, f_bound, "(x-2)^2")]:
    for method in methods:
        res = run_method(method, f, -2.0, 2.0, eps=1e-4)
        ex, ef = exact_errors(fid, res["x_hat"])
        task4_special_rows.append([
            name, method, res["Nf"], fmt(res["L_final"]),
            fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"]
        ])

# Задание 4: бюджет
task4_budget_rows = []
for fid in [3, 6]:
    f = FUNCS[fid]
    for method in methods:
        for N in [10, 20, 40]:
            res = run_method(method, f, -2.0, 2.0, budget=N)
            ex, ef = exact_errors(fid, res["x_hat"])
            task4_budget_rows.append([
                fid, method, N, res["Nf"], fmt(res["L_final"]),
                fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"]
            ])

# Задание 5
task5_rows = []
task5_excl = []
for a, b in [(-2.0, 2.0), (0.5, 2.0)]:
    for method in methods:
        res = run_method(method, g, a, b, eps=1e-4)
        # глобальный минимум на [-2,2] и [0.5,2] равен 0 в x=1.2
        ex = abs(res["x_hat"] - 1.2)
        ef = g(res["x_hat"]) - 0.0
        first_excl = None
        for step, aa, bb, LL in res["hist"]:
            if not (aa <= 1.2 <= bb):
                first_excl = step
                break
        task5_rows.append([
            f"[{a},{b}]", method, res["Nf"], fmt(res["L_final"]),
            fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"],
            first_excl if first_excl is not None else "--"
        ])

# Задание 6
task6_rows = []
for fid in [3, 5]:
    f = FUNCS[fid]
    for A in [1e-12, 1.0, 1e12]:
        for B in [0.0, 1e16]:
            ft = lambda x, f=f, A=A, B=B: A * f(x) + B
            res = run_method("golden", ft, -2.0, 2.0, eps=1e-6)
            ex, ef = exact_errors(fid, res["x_hat"])
            task6_rows.append([
                fid, fmt(A), fmt(B), res["Nf"], fmt(res["L_final"]),
                fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"]
            ])

# Задание 7
task7_rows = []
for fid in [3, 4, 5]:
    f = FUNCS[fid]
    for eps in [1e-4, 1e-6]:
        for method in ["golden", "brent"]:
            res = run_method(method, f, -2.0, 2.0, eps=eps)
            ex, ef = exact_errors(fid, res["x_hat"])
            steps = ""
            if method == "brent":
                steps = ",".join(h[4] for h in res["hist"][-5:])
            task7_rows.append([
                fid, method, fmt(eps), res["Nf"], fmt(res["L_final"]),
                fmt(res["x_hat"]), fmt(ex), fmt(ef), res["stop"], steps
            ])

# CSV
pd.DataFrame(task4_eps_rows, columns=[
    "fid","method","eps","Nf","L","xhat","Ex","Ef","stop"
]).to_csv("results_task4_eps.csv", index=False)
pd.DataFrame(task4_budget_rows, columns=[
    "fid","method","budget","Nf","L","xhat","Ex","Ef","stop"
]).to_csv("results_task4_budget.csv", index=False)
pd.DataFrame(task5_rows, columns=[
    "interval","method","Nf","L","xhat","Ex","Ef","stop","first_excl"
]).to_csv("results_task5.csv", index=False)
pd.DataFrame(task6_rows, columns=[
    "fid","A","B","Nf","L","xhat","Ex","Ef","stop"
]).to_csv("results_task6.csv", index=False)
pd.DataFrame(task7_rows, columns=[
    "fid","method","eps","Nf","L","xhat","Ex","Ef","stop","last_steps"
]).to_csv("results_task7.csv", index=False)

# ----------------------------- report.tex -----------------------------
report = r"""\documentclass[12pt,a4paper]{article}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{float}
\usepackage[margin=2cm]{geometry}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\title{Лабораторная работа 2\\В поисках минимума: кто ищет, тот всегда найдет}
\author{}
\date{}
\begin{document}
\maketitle
\tableofcontents
\newpage

\section{Простые свойства унимодальных функций}
Пусть $a<c<d<b$, а $f$ унимодальна на $[a,b]$, и $[\alpha,\beta]$~--- отрезок минимумов.

\begin{enumerate}
\item[(a)] Если $f(c)<f(d)$, то $[a,d]$ содержит точку минимума.
Действительно, если бы все точки минимума лежали правее $d$, то на $[a,d]$ функция не могла бы иметь значение в $c$ меньше, чем в $d$: на убывающем участке $f(c)>f(d)$, а на постоянном участке минимума $f(c)\ge f(d)$. Противоречие.
\item[(b)] Если $f(c)>f(d)$, симметрично получаем, что точка минимума не может лежать левее $c$, значит $[c,b]$ содержит точку минимума.
\item[(c)] Если $f(c)=f(d)$, то при выносе минимума левее $c$ или правее $d$ равенство возможно только внутри постоянного участка минимума; в обоих случаях $[c,d]$ пересекает $X_*$ и содержит точку минимума.
\end{enumerate}

Для монотонной функции минимум достигается на соответствующем конце: у неубывающей~--- в $a$, у невозрастающей~--- в $b$, у постоянной~--- в любой точке. Если $[a_k,b_k]$ содержит точку минимума $x_*$, то для $\hat x=(a_k+b_k)/2$
\[
E_x=|\hat x-x_*|\le \frac{b_k-a_k}{2}=\frac{L_k}{2}.
\]

Малая величина $E_f$ не влечёт малую $E_x$: для $f(x)=(x-c)^4$ при $x=c+\delta$ имеем $E_f=\delta^4$, $E_x=|\delta|$. При $\delta=10^{-3}$ получаем $E_f=10^{-12}$, но $E_x=10^{-3}$. Малая длина итогового интервала сама по себе не доказывает глобальность минимума: без унимодальности интервал может содержать локальный минимум, а глобальный уже быть исключён.

\section{Реализация методов}
Реализованы равномерный сеточный поиск, дихотомия, золотое сечение, поиск Фибоначчи и метод Брента. Для последовательных методов используется единое правило: при $f(c)\le f(d)$ сохраняется $[a,d]$, иначе $[c,b]$. Значения функции кэшируются, поэтому повторные вычисления не увеличивают $N_f$. Сначала вычисляются $f(a)$ и $f(b)$, в конце при необходимости вычисляется $f(\hat x)$.

\section{Как изменяется промежуток неопределённости}
Для дихотомии
\[
L_{k+1}=\frac{L_k+\delta}{2},\qquad
L_k=\delta+\frac{L_0-\delta}{2^k},\qquad
\lim_{k\to\infty}\frac{L_{k+1}}{L_k}=\frac12.
\]
На начальных итерациях отношение отличается от $1/2$ из-за добавки $\delta/2$.

Для золотого сечения
\[
\frac{L_{k+1}}{L_k}=\frac{\sqrt5-1}{2}\approx 0.618034.
\]

Для метода Фибоначчи при выбранном $m$
\[
L_k=L_0\frac{F_{m-k}}{F_m},\qquad
\frac{L_{k+1}}{L_k}=\frac{F_{m-k-1}}{F_{m-k}},\qquad
\lim_{m\to\infty}\frac{F_{m-1}}{F_m}=\frac{\sqrt5-1}{2}.
\]
Последний шаг рассматривается отдельно, поскольку после него интервал сокращается специальным образом.

\begin{figure}[H]
\centering
\includegraphics[width=0.8\textwidth]{figs/task3_L.png}
\caption{Длина интервала неопределённости $L_k$.}
\end{figure}
\begin{figure}[H]
\centering
\includegraphics[width=0.8\textwidth]{figs/task3_r.png}
\caption{Отношение соседних длин $L_{k+1}/L_k$.}
\end{figure}

\section{Сравнение функций, точности и бюджета}
Для функций задания~4:
\begin{align*}
f_1(x)&=x, & f_*&=-2, & X_*&=\{-2\};\\
f_2(x)&=-x, & f_*&=-2, & X_*&=\{2\};\\
f_3(x)&=(x-c)^2, & f_*&=0, & X_*&=\{c\};\\
f_4(x)&=|x-c|, & f_*&=0, & X_*&=\{c\};\\
f_5(x)&=(x-c)^4, & f_*&=0, & X_*&=\{c\};\\
f_6(x)&=(\max\{|x-c|-r,0\})^2, & f_*&=0, & X_*&=[c-r,c+r].
\end{align*}
Для $f_6$ расстояние до $X_*$ равно $\max\{|x-c|-r,0\}$.

"""

report += latex_table(
    ["f", "метод", r"$\varepsilon_x$", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп"],
    task4_eps_rows,
    "Заданная точность на $f_1,\\dots,f_6$.",
    "tab:task4eps",
    colspec="ccccccccc"
)

report += latex_table(
    ["функция", "метод", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп"],
    task4_special_rows,
    "Постоянная функция и граничный минимум при $\\varepsilon_x=10^{-4}$.",
    "tab:task4special",
    colspec="cccccccc"
)

report += latex_table(
    ["f", "метод", r"$N$", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп"],
    task4_budget_rows,
    "Заданный бюджет для $f_3$ и $f_6$.",
    "tab:task4budget",
    colspec="ccccccccc"
)

report += r"""
Одинаковое число итераций не означает одинаковые затраты: у дихотомии на шаге два новых вычисления, у золотого сечения и Фибоначчи~--- одно. Лучший метод по $E_x$ не обязан совпадать с лучшим по $E_f$: например, для плоских функций малое $E_f$ достигается при заметном $E_x$. При известном бюджете методы нужно останавливать до шага, который превысит бюджет; сетка при этом выбирает максимальное допустимое число узлов. Если $X_*$~--- отрезок, то проверка ответа по $E_x$ и $E_f$ ведёт себя по-разному: попадание в отрезок минимумов даёт $E_x=0$, но $E_f$ может быть уже нулевым на всём отрезке.

\section{Что происходит без унимодальности}
Для
\[
g(x)=\min\{(x-1.2)^2,(x+0.8)^2+0.15\}
\]
на $[-2,2]$ глобальный минимум равен $0$ в точке $x=1.2$, поскольку первый квадрат неотрицателен и обращается в ноль при $x=1.2$. В точке $x=-0.8$ второй квадрат даёт $0.15$, то есть это лишь локальный минимум. На $[0.5,2]$ функция совпадает с $(x-1.2)^2$, поэтому унимодальность там не нарушается.

"""

report += latex_table(
    ["отрезок", "метод", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп", "первый вынос"],
    task5_rows,
    "Поведение методов на неунимодальной функции $g$.",
    "tab:task5",
    colspec="ccccccccc"
)

report += r"""
Совпадение ответа с глобальным минимумом в отдельном запуске не доказывает применимость метода к любым неунимодальным функциям: методы используют только сравнения значений и гарантируют сокращение интервала лишь при унимодальности. На неунимодальной функции глобальный минимум может быть исключён на первом же шаге, где сравнение $f(c)$ и $f(d)$ не отражает положение всех минимумов.

\section{Масштабирование значений функции}
Пусть $\tilde f(x)=Af(x)+B$, $A>0$. Тогда
\[
\tilde f(x_1)\le \tilde f(x_2)\iff Af(x_1)+B\le Af(x_2)+B\iff f(x_1)\le f(x_2).
\]
Порядок значений и множество минимумов сохраняются. В точной арифметике последовательность решений метода сравнений не меняется. В машинной арифметике при больших $B$ и малых разностях $Af(x_1)-Af(x_2)$ сравнение может измениться из-за округления.

"""

report += latex_table(
    ["f", r"$A$", r"$B$", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп"],
    task6_rows,
    "Золотое сечение для $\\tilde f=Af+B$ при $\\varepsilon_x=10^{-6}$.",
    "tab:task6",
    colspec="ccccccccc"
)

report += r"""
Точность найденной точки следует оценивать также по исходной $f$: разность больших смещённых значений может быть вычислена неточно. Математическая инвариантность не означает инвариантности машинного счёта.

\section{Реализация метода Брента}
По трём точкам $x_1,x_2,x_3$ со значениями $f_1,f_2,f_3$ вершина интерполяционной параболы находится выделением полного квадрата:
\[
x=x_2-\frac12\frac{(x_2-x_1)^2(f_2-f_3)-(x_2-x_3)^2(f_2-f_1)}
{(x_2-x_1)(f_2-f_3)-(x_2-x_3)(f_2-f_1)}.
\]
Если параболический шаг выходит за интервал, даёт слишком малое сокращение или точки совпадают, используется шаг золотого сечения. Тип каждого шага сохраняется.

"""

report += latex_table(
    ["f", "метод", r"$\varepsilon_x$", r"$N_f$", r"$L$", r"$\hat x$", r"$E_x$", r"$E_f$", "стоп", "последние шаги"],
    task7_rows,
    "Сравнение золотого сечения и метода Брента.",
    "tab:task7",
    colspec="cccccccccc"
)

report += r"""
Фактический критерий остановки указан в таблицах. Если остановка произошла по бюджету или из-за округления, это не даёт такой же гарантии точности, как остановка по длине интервала.

\end{document}
"""

with open("report.tex", "w", encoding="utf-8") as f:
    f.write(report)

print("Готово: report.tex, figs/, results_*.csv")
