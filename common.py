"""Code shared by the three notebooks: scenario-7 data, metrics, and export of TikZ figures and tables.

Data: scenario 7 of the 1D synthetic example of Park et al. (2022), sec. 4, replicate 0, with TWO-SIDED outliers:
    f(x) = 0.3 + 0.4x + 0.5·sin(2.7x) + 1.1/(1 + x²),   x ~ U(−3, 3)
    y = f(x) + ε,   ε ~ (1 − q)·N(0, σ²) + q·N(±μo, σ²),   q = 0.2, μo = 5, σ² = μo/12
    (the sign of each outlier is + or − with probability 1/2). 300 training points and 1000 NOISE-FREE test points (y = f).
Metrics on the noise-free test set: MSE, MAE, R² and NLPD. The NLPD uses the predictive of y (noise included;
for the Gaussian-uniform models, only the Gaussian inlier component), evaluated at the true f, for every GP and BNN (methods logpdf in
gp.py and bnn.py); XGBoost has none.

Everything is exported to results/:
    true-f.dat, train.dat                true curve (grid) and training data (x y outlier)
    <model>.dat                          prediction on the grid: x mean [lower upper] (band = mean ∓ 2 latent σ of f)
    flagged-<family>.dat                 points with P(inlier | x, y) < 0.5 under the Gaussian-uniform model
    metrics-<family>.csv                 metrics of each model of the family (gp, bnn, xgboost)
    fits-all.tex                         figure (pgfplots) with every model (GP | BNN columns)
    metrics-table.tex, document.tex      single table (MSE, MAE, R², NLPD) and document with the table and fits-all
The figures do NOT embed data: they load the .dat files in results/ (path \\demopath, current folder by default).
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# ----------------------------------------------------------------------------- data
Q, MU_O, SIGMA2 = 0.2, 5.0, 5.0 / 12
N_TRAIN, N_TEST = 300, 1000
# Seed of the replicate: (base seed, dimension, scenario, replicate)
DATA_SEED = [2022, 1, 7, 0]
GRID = np.linspace(-3, 3, 300)   # where the curves are drawn


def true_f(x):
    x = np.asarray(x, dtype=float)
    return 0.3 + 0.4 * x + 0.5 * np.sin(2.7 * x) + 1.1 / (1 + x**2)


def generate_data():
    """Returns a dict with x_train, y_train, outlier (bool), x_test, f_test. Deterministic (fixed seed).
    The order of the random draws matters: changing it changes the data."""
    rng = np.random.default_rng(DATA_SEED)
    x_tr = rng.uniform(-3, 3, (N_TRAIN, 1))[:, 0]
    x_te = rng.uniform(-3, 3, (N_TEST, 1))[:, 0]
    outlier = rng.random(N_TRAIN) < Q
    eps = rng.normal(0.0, np.sqrt(SIGMA2), N_TRAIN)
    sign = rng.choice([-1.0, 1.0], N_TRAIN)
    y_tr = true_f(x_tr) + eps + np.where(outlier, sign * MU_O, 0.0)
    return dict(x_train=x_tr, y_train=y_tr, outlier=outlier, x_test=x_te, f_test=true_f(x_te))


def metrics(f, mean):
    """MSE, MAE and R² of the point prediction against the true f, with R² = 1 − MSE / Var(f).
    The NLPD (NaN here) is filled in by the GP and BNN notebooks with the logpdf method of each model."""
    err = f - mean
    mse = float(np.mean(err**2))
    return dict(mse=mse, mae=float(np.mean(np.abs(err))), r2=1 - mse / float(np.var(f)), nlpd=np.nan)


def quick_plot(data, mean, band=None, title="", flagged=None, band_label="±2σ (latent f)"):
    """Quick view of a fit in the notebook (matplotlib); the final figures are the TikZ ones."""
    import matplotlib.pyplot as plt
    out = data["outlier"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(data["x_train"][~out], data["y_train"][~out], s=8, c="0.6", label="Inlier")
    ax.scatter(data["x_train"][out], data["y_train"][out], s=14, c="k", marker="x", lw=0.7, label="Outlier (true)")
    if flagged is not None and flagged.any():
        ax.scatter(data["x_train"][flagged], data["y_train"][flagged], s=50, facecolors="none",
                   edgecolors="tab:red", lw=0.8, label="Flagged, P(inlier) < 0.5")
    if band is not None:   # band = (lower, upper)
        ax.fill_between(GRID, band[0], band[1], color="tab:blue", alpha=0.2, label=band_label)
    ax.plot(GRID, true_f(GRID), "k--", lw=1.2, label="True f")
    ax.plot(GRID, mean, c="tab:blue", lw=1.8, label="Prediction")
    ax.set(xlabel="x", ylabel="y", title=title, xlim=(-3, 3))
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    plt.show()


# ----------------------------------------------------------------------------- models and colours
LIKELIHOODS = {   # key → (name in figures, file suffix, colour)
    "gaussian": ("Gaussian", "gauss", "1F5F8B"),
    "laplace": ("Laplace", "laplace", "2A9D8F"),
    "studentt": ("Student-$t$", "studentt", "7B3294"),
    "gaussian_uniform": ("Gaussian--uniform (GU)", "gauss-uniform", "C0392B"),
}
XGB = ("XGBoost", "xgboost", "E69F00")


def file_name(family, key):
    return "xgboost" if family == "xgboost" else f"{family}-{LIKELIHOODS[key][1]}"


# ----------------------------------------------------------------------------- data export
def _dat(df, name):
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{name}.dat", sep=" ", index=False, float_format="%.6f")


def save_data(data):
    """True curve on the grid and training data (identical for the three notebooks)."""
    _dat(pd.DataFrame({"x": GRID, "f": true_f(GRID)}), "true-f")
    _dat(pd.DataFrame({"x": data["x_train"], "y": data["y_train"], "outlier": data["outlier"].astype(int)}), "train")


def save_prediction(family, key, mean, band=None):
    """Prediction on the grid; with band = (lower, upper), also the interval."""
    band = {} if band is None else {"lower": band[0], "upper": band[1]}
    _dat(pd.DataFrame({"x": GRID, "mean": mean, **band}), file_name(family, key))


def save_flagged(family, data, flagged):
    """Training points that the Gaussian-uniform model flags as outliers (P(inlier | x, y) < 0.5)."""
    _dat(pd.DataFrame({"x": data["x_train"][flagged], "y": data["y_train"][flagged]}), f"flagged-{family}")


def save_metrics(family, rows):
    """rows: list of dicts with key (likelihood or "xgboost"), mse, mae, r2, nlpd and, optionally, n_flagged."""
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"metrics-{family}.csv", index=False)


# ----------------------------------------------------------------------------- TikZ figures
def _styles():
    y = pd.read_csv(RESULTS / "train.dat", sep=" ").y
    ylim = (np.floor(y.min() - 0.5), np.ceil(y.max() + 0.5))
    colours = [(f"demo{f}{a.replace('-', '')}", c) for f in ("gp", "bnn") for _, a, c in LIKELIHOODS.values()]
    colours += [("demoxgboost", XGB[2]), ("demoGU", LIKELIHOODS["gaussian_uniform"][2])]
    return ("\\providecommand{\\demopath}{.}\n"
            + "\n".join(f"\\definecolor{{{n}}}{{HTML}}{{{c}}}" for n, c in colours) + "\n"
            "\\pgfplotsset{\n"
            "  demoaxes/.style={\n"
            f"    xmin=-3, xmax=3, ymin={ylim[0]:.1f}, ymax={ylim[1]:.1f},\n"
            "    grid=major, grid style={gray!20}, axis line style={gray!60}, tick style={gray!60},\n"
            "    tick label style={font=\\footnotesize}, label style={font=\\small}, title style={font=\\small},\n"
            "    unbounded coords=discard, legend cell align=left,\n"
            "    legend style={font=\\scriptsize, draw=none, fill=white, fill opacity=0.85, text opacity=1},\n"
            "  },\n"
            "  demoInlier/.style={only marks, mark=*, mark size=0.7pt, gray!60},\n"
            "  demoOutlier/.style={only marks, mark=x, mark size=1.4pt, line width=0.4pt, black},\n"
            "  demoFlagged/.style={only marks, mark=o, mark size=2.2pt, line width=0.4pt, demoGU},\n"
            "  demoF/.style={black, dashed, line width=0.8pt},\n"
            "}\n")


def _plots(family, key, with_legend, n_flagged=0):
    """Body of an axis: data, true f, ±2σ band (GP/BNN) and prediction. No metrics (they go in the table)."""
    name = file_name(family, key)
    colour = "demo" + name.replace("-", "")
    leg = (lambda t: f"\\addlegendentry{{{t}}}\n") if with_legend else (lambda t: "")
    s = ("\\addplot[demoInlier] table[x=x, y=y, restrict expr to domain={\\thisrow{outlier}}{0:0}] {\\demopath/train.dat};\n"
         + leg("Inlier")
         + "\\addplot[demoOutlier] table[x=x, y=y, restrict expr to domain={\\thisrow{outlier}}{1:1}] {\\demopath/train.dat};\n"
         + leg("Outlier (true)"))
    if key == "gaussian_uniform" and n_flagged > 0:   # an empty \addplot shifts the legend entries in pgfplots
        s += (f"\\addplot[demoFlagged] table[x=x, y=y] {{\\demopath/flagged-{family}.dat}};\n"
              + leg("Flagged, $P(\\text{inlier}) < 0.5$"))
    if family != "xgboost":
        s += (f"\\addplot[name path=upper, draw=none, forget plot] table[x=x, y=upper] {{\\demopath/{name}.dat}};\n"
              f"\\addplot[name path=lower, draw=none, forget plot] table[x=x, y=lower] {{\\demopath/{name}.dat}};\n"
              f"\\addplot[fill={colour}, fill opacity=0.2, draw=none, area legend] fill between[of=upper and lower];\n"
              + leg(BAND_LABEL))
    s += ("\\addplot[demoF] table[x=x, y=f] {\\demopath/true-f.dat};\n" + leg("True $f$")
          + f"\\addplot[{colour}, line width=1.1pt] table[x=x, y=mean] {{\\demopath/{name}.dat}};\n" + leg("Prediction"))
    return s


BAND_LABEL = "$\\pm 2\\sigma$ (latent $f$)"   # legend of the band (same for every model)


def _title(family, key):
    return XGB[0] if family == "xgboost" else f"{family.upper()}, {LIKELIHOODS[key][0]}"


def _n_flagged(family):
    t = pd.read_csv(RESULTS / f"metrics-{family}.csv").set_index("key")
    return int(t.n_flagged.get("gaussian_uniform", 0) or 0) if "n_flagged" in t else 0


def write_figure_all():
    """Single figure with every model (results/fits-all.tex), 2 columns × 5 rows:
    left column = GP, right column = BNN, one row per likelihood (Gaussian, Laplace, Student-t, GU);
    last row = XGBoost (left) and the legend (right, empty slot). Needs the results of the three notebooks."""
    styles = _styles()
    flags = {"gp": _n_flagged("gp"), "bnn": _n_flagged("bnn"), "xgboost": 0}
    panels = []
    for key in LIKELIHOODS:   # groupplot fills row by row: GP, BNN, GP, BNN, ...
        panels += [("gp", key), ("bnn", key)]
    panels.append(("xgboost", "xgboost"))
    body = ""
    for i, (fam, key) in enumerate(panels):
        row, col = divmod(i, 2)
        options = [f"title={{{_title(fam, key)}}}"]
        if row == 4 or (row == 3 and col == 1):   # x label on the bottom panel of each column
            options.append("xlabel={$x$}")
        if col == 0:
            options.append("ylabel={$y$}")
        legend = (fam, key) == ("bnn", "gaussian_uniform")   # has every entry; legend drawn in the empty slot below
        if legend:
            options.append("legend style={at={(rel axis cs:0.5,-1.03)}, anchor=center, font=\\small}")
        body += f"\\nextgroupplot[{', '.join(options)}]\n" + _plots(fam, key, legend, flags[fam])
    tex = (styles + "\\begin{tikzpicture}\n"
           "\\begin{groupplot}[demoaxes, group style={group size=2 by 5, horizontal sep=1.2cm, vertical sep=1.5cm},\n"
           "  width=7.5cm, height=4.6cm]\n" + body + "\\end{groupplot}\n\\end{tikzpicture}\n")
    (RESULTS / "fits-all.tex").write_text(tex)


# ----------------------------------------------------------------------------- table and document
def _available_metrics():
    return {f: pd.read_csv(RESULTS / f"metrics-{f}.csv") for f in ("gp", "bnn", "xgboost")
            if (RESULTS / f"metrics-{f}.csv").exists()}


def write_table():
    """Single booktabs table with MSE, MAE, R² and NLPD of every model run so far (best value of each column in bold).
    R² = 1 − MSE / Var(f_test), against the true f of the noise-free test set."""
    avail = _available_metrics()
    var_f = float(np.var(generate_data()["f_test"]))
    for t in avail.values():
        t["r2"] = 1 - t["mse"] / var_f
    allm = pd.concat(avail.values())
    best = {k: allm[k].min() for k in ("mse", "mae", "nlpd")}
    best["r2"] = allm["r2"].max()
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule", "Family & Likelihood & MSE & MAE & $R^2$ & NLPD \\\\"]
    for family, t in avail.items():
        lines.append("\\midrule")
        for _, row in t.iterrows():
            cells = []
            for k, fmt in (("mse", "{:.3f}"), ("mae", "{:.3f}"), ("r2", "{:.3f}"), ("nlpd", "{:.3f}")):
                v = row[k]
                c = "--" if pd.isna(v) else fmt.format(v)
                cells.append(f"\\textbf{{{c}}}" if not pd.isna(v) and np.isclose(v, best[k]) else c)
            head = ("\\multicolumn{2}{l}{XGBoost}" if family == "xgboost"
                    else f"{family.upper()} & {LIKELIHOODS[row.key][0]}")
            lines.append(f"{head} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (RESULTS / "metrics-table.tex").write_text("\n".join(lines) + "\n")


def write_document(compile_pdf=True):
    """LaTeX document with the single table and the single figure with every model (results/document.tex). Compiled if pdflatex is
    available. Each notebook calls it at the end: after running all three, the document is complete."""
    write_table()
    avail = _available_metrics()
    data = ("Scenario 7 of the 1D synthetic example of Park et al.\\ (2022): "
            "$f(x) = 0.3 + 0.4x + 0.5\\sin(2.7x) + 1.1/(1+x^2)$, $x \\sim U(-3, 3)$, "
            f"{N_TRAIN} training points with noise "
            "$\\varepsilon \\sim (1-q)\\,\\mathcal{N}(0, \\sigma^2) + q\\,\\mathcal{N}(\\pm\\mu_o, \\sigma^2)$, "
            f"$q = {Q:g}$, $\\mu_o = {MU_O:g}$, $\\sigma^2 = {SIGMA2:.3f}$ (two-sided outliers), "
            f"and {N_TEST} noise-free test points. One replicate.")
    band = "Shaded band: $\\pm 2\\sigma$ of the latent posterior of $f$ (noise excluded)."

    parts = ["\\documentclass[11pt]{article}", "\\usepackage[margin=2cm]{geometry}",
             "\\usepackage{amsmath,booktabs}", "\\usepackage{pgfplots}",
             "\\usepgfplotslibrary{fillbetween,groupplots}", "\\pgfplotsset{compat=1.18}",
             "\\begin{document}", "\\section*{Synthetic example: scenario 7}", data,
             "\\begin{table}[h]\n\\centering\n\\caption{Metrics on the noise-free test set ($y = f$). NLPD uses the "
             "predictive of $y$ (noise included; for the Gaussian--uniform models, only the Gaussian inlier component), evaluated "
             "at the true $f$, for every model; XGBoost has no predictive distribution. R$^2 = 1 - \\text{MSE}/\\operatorname{Var}(f)$. Best value of each column in bold.}\n"
             "\\input{metrics-table.tex}\n\\end{table}"]
    if all(f in avail for f in ("gp", "bnn", "xgboost")):   # the single figure needs the three notebooks
        write_figure_all()
        parts.append("\\begin{figure}[h]\n\\centering\n\\resizebox{!}{0.8\\textheight}{\\input{fits-all.tex}}\n"
                     f"\\caption{{Fits of every model. Left: Gaussian processes; right: Bayesian neural networks; "
                     f"one row per likelihood, XGBoost at the bottom; data as in the text above. {band}}}\n\\end{{figure}}")
    else:
        parts.append("Run the three notebooks to get the figure with every model.")
    parts.append("\\end{document}")
    (RESULTS / "document.tex").write_text("\n".join(parts) + "\n")
    if compile_pdf and shutil.which("pdflatex"):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "document.tex"],
                           cwd=RESULTS, capture_output=True, text=True)
        for ext in (".aux", ".log"):
            (RESULTS / f"document{ext}").unlink(missing_ok=True)
        print("document.pdf compiled" if r.returncode == 0 else f"pdflatex failed:\n{r.stdout[-1500:]}")
