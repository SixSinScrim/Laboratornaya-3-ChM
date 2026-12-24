from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris


out = Path(__file__).with_name("lab3_results")
out.mkdir(exist_ok=True)
rng = np.random.default_rng(67)

A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate((rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)))
rng.shuffle(C)
samples = {"A": A, "B": B, "C": C}
pd.DataFrame(samples).to_csv(out / "samples.csv", index=False)

iris_data = load_iris(as_frame=True)
iris = iris_data.data.copy()
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris["species"] = iris_data.target.map(dict(enumerate(iris_data.target_names)))
iris.to_csv(out / "iris.csv", index=False)
features = list(iris.columns[:4])
species = [str(name) for name in iris_data.target_names]
groups = {name: iris.loc[iris.species == name, "petal_length"].to_numpy()
          for name in species}

rows = []
for name, values in {**samples, **{key: iris[key].to_numpy() for key in features}}.items():
    q1, q3 = np.quantile(values, [0.25, 0.75])
    rows.append([name, len(values), np.min(values), np.max(values),
                 np.mean(values), np.median(values), np.std(values, ddof=1),
                 q1, q3, np.max(values) - np.min(values), q3 - q1])
summary = pd.DataFrame(rows, columns=["dataset", "n", "min", "max", "mean",
                                      "median", "std", "Q1", "Q3", "range", "IQR"])
summary.to_csv(out / "summary.csv", index=False)

by_species = iris.groupby("species")["petal_length"].agg(["count", "mean", "median", "std"])
by_species["Q1"] = iris.groupby("species")["petal_length"].quantile(0.25)
by_species["Q3"] = iris.groupby("species")["petal_length"].quantile(0.75)
by_species["IQR"] = by_species.Q3 - by_species.Q1
by_species.to_csv(out / "petal_length_by_species.csv")
sorted_A = np.sort(A)
correlation = iris[features].corr(method="pearson")
correlation.to_csv(out / "correlation.csv")
upper = correlation.where(np.triu(np.ones(correlation.shape), 1).astype(bool)).stack()
best_pair = upper.abs().idxmax()
shares = {name: np.mean(values <= 4) for name, values in groups.items()}

print("Iris: первые пять строк")
print(iris.head().to_string(index=False))
print("Размер:", iris.shape)
print("Типы столбцов:\n", iris.dtypes.to_string())
print("Пропуски:\n", iris.isna().sum().to_string())
print("Виды:\n", iris.species.value_counts().to_string())
print("A, первые пять:", sorted_A[:5])
print("A, последние пять:", sorted_A[-5:])
print("Наибольшее стандартное отклонение:", summary.loc[summary.dataset.isin(samples)].sort_values("std").iloc[-1].dataset)
print("Наибольший IQR Iris:", summary.loc[summary.dataset.isin(features)].sort_values("IQR").iloc[-1].dataset)
print("Максимальная корреляция:", best_pair, correlation.loc[best_pair])
print("Доля petal_length <= 4 см:", {name: round(float(value), 2) for name, value in shares.items()})

colors = {"A": "#3565ba", "B": "#db8733", "C": "#419978",
          "setosa": "#3565ba", "versicolor": "#db8733", "virginica": "#419978"}

def save_png(name):
    plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=160)
    plt.close()

def save_html(fig, name):
    fig.write_html(out / f"{name}.html", include_plotlyjs=True)

def ecdf(values):
    x = np.sort(values)
    return np.r_[x[0] - 0.01, x], np.r_[0, np.arange(1, len(x) + 1) / len(x)]

edges = np.linspace(min(v.min() for v in samples.values()),
                    max(v.max() for v in samples.values()), 21)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
plotly_fig = make_subplots(rows=1, cols=3, subplot_titles=list(samples))
for i, (name, values) in enumerate(samples.items()):
    axes[i].hist(values, bins=edges, color=colors[name], edgecolor="white")
    axes[i].axvline(np.mean(values), color="black", label="Среднее")
    axes[i].axvline(np.median(values), color="red", linestyle="--", label="Медиана")
    axes[i].set_title(name)
    axes[i].set_xlabel("Значение")
    axes[i].legend(fontsize=8)
    plotly_fig.add_trace(go.Histogram(x=values, xbins=dict(start=edges[0], end=edges[-1],
                    size=edges[1] - edges[0]), marker_color=colors[name], showlegend=False),
                    row=1, col=i + 1)
    plotly_fig.add_vline(x=float(np.mean(values)), line_color="black", row=1, col=i + 1)
    plotly_fig.add_vline(x=float(np.median(values)), line_color="red", line_dash="dash", row=1, col=i + 1)
axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Гистограммы A, B и C")
save_png("hist_ABC")
plotly_fig.update_layout(title="Гистограммы A, B и C", bargap=0.03)
plotly_fig.update_xaxes(title_text="Значение")
plotly_fig.update_yaxes(title_text="Число наблюдений")
save_html(plotly_fig, "hist_ABC")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, bins in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=bins, range=(C.min(), C.max()), color=colors["C"], edgecolor="white")
    ax.set_title(f"{bins} интервалов")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Число наблюдений")
fig.suptitle("Выборка C: разное число интервалов")
save_png("hist_C_bins")

counts = iris.species.value_counts().reindex(species)
fig, ax = plt.subplots(figsize=(6, 3.7))
bars = ax.bar(species, counts, color=[colors[name] for name in species])
ax.bar_label(bars, [f"{n} ({n / len(iris):.1%})" for n in counts], padding=3)
ax.set_ylim(0, max(counts) * 1.2)
ax.set_ylabel("Число растений")
ax.set_title("Число растений по видам Iris")
save_png("iris_species")

fig, ax = plt.subplots(figsize=(6, 3.7))
ax.boxplot([groups[name] for name in species], tick_labels=species, whis=1.5)
ax.set_ylabel("Длина лепестка, см")
ax.set_title("Длина лепестка по видам Iris")
save_png("iris_boxplot")

fig, ax = plt.subplots(figsize=(6.3, 4.1))
plotly_fig = go.Figure()
for name in species:
    part = iris[iris.species == name]
    ax.scatter(part.petal_length, part.petal_width, label=name, color=colors[name], alpha=0.7)
    plotly_fig.add_trace(go.Scatter(x=part.petal_length, y=part.petal_width,
                         mode="markers", name=name, marker_color=colors[name]))
ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Ширина лепестка, см")
ax.set_title("Связь размеров лепестка Iris")
ax.legend()
save_png("iris_scatter")
plotly_fig.update_layout(title="Связь размеров лепестка Iris",
                         xaxis_title="Длина лепестка, см", yaxis_title="Ширина лепестка, см")
save_html(plotly_fig, "iris_scatter")

plotly_fig = go.Figure(go.Heatmap(z=correlation.values, x=features, y=features,
                        zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                        text=np.round(correlation.values, 2), texttemplate="%{text:.2f}"))
plotly_fig.update_layout(title="Корреляции Пирсона между измерениями Iris")
save_html(plotly_fig, "iris_correlation")

fig, ax = plt.subplots(figsize=(7, 4))
plotly_fig = go.Figure()
for name, values in samples.items():
    x, y = ecdf(values)
    ax.step(x, y, where="post", label=name, color=colors[name])
    ax.axvline(np.median(values), color=colors[name], linestyle="--", alpha=0.6)
    plotly_fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv",
                         name=name, line_color=colors[name]))
    plotly_fig.add_vline(x=float(np.median(values)), line_color=colors[name], line_dash="dash")
ax.set(xlabel="Значение", ylabel="Накопленная доля", ylim=(0, 1.02),
       title="Эмпирические функции распределения A, B и C")
ax.legend()
save_png("ecdf_ABC")
plotly_fig.update_layout(title="Эмпирические функции распределения A, B и C",
                         xaxis_title="Значение", yaxis_title="Накопленная доля")
plotly_fig.update_yaxes(range=[0, 1.02])
save_html(plotly_fig, "ecdf_ABC")

fig, ax = plt.subplots(figsize=(7, 4))
plotly_fig = go.Figure()
for name, values in groups.items():
    x, y = ecdf(values)
    ax.step(x, y, where="post", label=name, color=colors[name])
    ax.axvline(np.median(values), color=colors[name], linestyle="--", alpha=0.6)
    plotly_fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv",
                         name=name, line_color=colors[name]))
    plotly_fig.add_vline(x=float(np.median(values)), line_color=colors[name], line_dash="dash")
ax.axvline(4, color="gray", linestyle=":", label="4 см")
ax.set(xlabel="Длина лепестка, см", ylabel="Накопленная доля", ylim=(0, 1.02),
       title="Эмпирические распределения длины лепестка")
ax.legend()
save_png("ecdf_iris")
plotly_fig.add_vline(x=4, line_color="gray", line_dash="dot")
plotly_fig.update_layout(title="Эмпирические распределения длины лепестка",
                         xaxis_title="Длина лепестка, см", yaxis_title="Накопленная доля")
plotly_fig.update_yaxes(range=[0, 1.02])
save_html(plotly_fig, "ecdf_iris")

chosen = "versicolor"
values = groups[chosen]
bootstrap = rng.choice(values, size=(1000, len(values)), replace=True)
boot_means = bootstrap.mean(axis=1)
boot_medians = np.median(bootstrap, axis=1)
pd.DataFrame({"mean": boot_means, "median": boot_medians}).to_csv(out / "bootstrap.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, result, original, label in [(axes[0], boot_means, values.mean(), "Среднее"),
                                    (axes[1], boot_medians, np.median(values), "Медиана")]:
    ax.hist(result, bins=20, color="#7489bf", edgecolor="white")
    ax.axvline(original, color="red", label=f"Исходное: {original:.2f}")
    ax.set_title(label)
    ax.set_xlabel("Длина лепестка, см")
    ax.set_ylabel("Число повторов")
    ax.legend()
fig.suptitle("Бутстреп: versicolor, 1000 выборок")
save_png("bootstrap")
print("Бутстреп, исходные среднее и медиана:", values.mean(), np.median(values))
print("Бутстреп, разброс средних и медиан:", boot_means.std(ddof=1), boot_medians.std(ddof=1))

