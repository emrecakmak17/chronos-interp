"""
Chronos davranış deneyleri (baseline): mean reversion, trend ve volatility.

Her kavram için doğru cevap teoriden biliniyor; Chronos'un tahminini teoriyle karşılaştırıyoruz.

1) mean_reversion (ortalamaya dönüş) – AR(1):  x_t = mu + rho*(x_{t-1} - mu) + sigma*eps_t
   Metrik: reversion slope (geri dönüş eğimi). Teori: rho^h   (rho = 1 -> random walk, eğim hep 1)

2) trend – drift'li random walk:  x_t = x_{t-1} + drift + sigma*eps_t
   Metrik: tahminin adım başına eğimi (median[h] - son değer) / h. Teori: drift

3) volatility (oynaklık) – random walk, farklı sigma'lar
   Metrik: tahmin aralığı genişliği / teorik genişlik. Teori: 1
   (h adım sonra fark ~ N(0, sigma^2 * h), yani %10-%90 aralığı = 2 * 1.2816 * sigma * sqrt(h))

Çalıştırma: PyCharm'da sağ tık -> Run. Hangi denemenin çalışacağını aşağıdaki ACTIVE belirler.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

# ============================ DENEMELER ============================
# Her deneme bir öncekinden TEK bir şeyi değiştirir. Yeni deneme eklemek için bir satır kopyala.
DEFAULTS = {
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,               # seviye (fiyat gibi)
    "sigma": 1.0,              # gürültü büyüklüğü
    "preprocess": "none",      # "none" | "standardize" (Chronos makalesi Bölüm 5.7'nin önerisi)
    "context_length": 200,
    "horizon": 30,
    "n_series": 30,
    "num_samples": 50,
    "seed": 0,
}

EXPERIMENTS = {
    # --- mean reversion ---
    "exp1_baseline":    {"concept": "mean_reversion", "values": [0.0, 0.5, 0.9, 1.0]},
    "exp2_mu10":        {"concept": "mean_reversion", "values": [0.0, 0.5, 0.9, 1.0], "mu": 10.0},
    "exp3_standardize": {"concept": "mean_reversion", "values": [0.0, 0.5, 0.9, 1.0], "preprocess": "standardize"},
    # --- volatility ---
    "exp4_volatility":  {"concept": "volatility", "values": [0.5, 1.0, 2.0, 4.0]},
    # --- trend ---
    "exp5_trend":       {"concept": "trend", "values": [0.0, 0.05, 0.1, 0.2]},
}

ACTIVE = "exp4_volatility"   # <-- çalıştırmak istediğin denemenin adı
# ===================================================================


# ----------------------------- veri üretimi -----------------------------
def make_series(concept, value, n, length, mu, sigma, rng):
    x = np.empty((n, length))
    eps = rng.standard_normal((n, length))
    if concept == "mean_reversion":
        rho = value
        if rho < 1:
            x[:, 0] = mu + sigma / np.sqrt(1 - rho**2) * eps[:, 0]   # durağan dağılımdan başla
        else:
            x[:, 0] = mu
        for t in range(1, length):
            x[:, t] = mu + rho * (x[:, t - 1] - mu) + sigma * eps[:, t]
    elif concept == "trend":
        x[:, 0] = mu
        for t in range(1, length):
            x[:, t] = x[:, t - 1] + value + sigma * eps[:, t]
    elif concept == "volatility":
        x[:, 0] = mu
        for t in range(1, length):
            x[:, t] = x[:, t - 1] + value * eps[:, t]
    else:
        raise ValueError(concept)
    return x


# ----------------------------- Chronos tahmini -----------------------------
def forecast(pipe, series, cfg):
    """Örnek yolları döndürür: (n_series, num_samples, horizon)."""
    if cfg["preprocess"] == "standardize":
        m = series.mean(axis=1, keepdims=True)
        s = series.std(axis=1, keepdims=True) + 1e-8
        inp = (series - m) / s
    else:
        inp = series
    samples = pipe.predict(
        torch.tensor(inp, dtype=torch.float32),
        prediction_length=cfg["horizon"],
        num_samples=cfg["num_samples"],
    ).numpy()
    if cfg["preprocess"] == "standardize":
        samples = samples * s[:, :, None] + m[:, :, None]
    return samples


# ----------------------------- metrikler -----------------------------
def metric(concept, value, series, samples, cfg):
    """(model_curve, theory_curve), ikisi de horizon uzunluğunda."""
    H = cfg["horizon"]
    h = np.arange(1, H + 1)
    median = np.median(samples, axis=1)
    last = series[:, -1]
    if concept == "mean_reversion":
        d0 = last - cfg["mu"]
        dev = median - cfg["mu"]
        model = (dev * d0[:, None]).sum(0) / (d0**2).sum()
        theory = value**h
    elif concept == "trend":
        model = ((median - last[:, None]) / h).mean(0)
        theory = np.full(H, value)
    elif concept == "volatility":
        q10, q90 = np.quantile(samples, [0.1, 0.9], axis=1)
        width = (q90 - q10).mean(0)
        model = width / (2 * 1.2816 * value * np.sqrt(h))
        theory = np.ones(H)
    return model, theory


def theory_mean(concept, value, last, h, cfg):
    if concept == "mean_reversion":
        return cfg["mu"] + value**h * (last - cfg["mu"])
    if concept == "trend":
        return last + value * h
    return np.full(len(h), last)


LABELS = {
    "mean_reversion": ("rho", "Reversion slope (geri dönüş eğimi)", "teori: rho^h"),
    "trend": ("drift", "Adım başına tahmin eğimi", "teori: drift"),
    "volatility": ("sigma", "Aralık genişliği / teorik (sigma*sqrt(h))", "teori: 1"),
}


# ----------------------------- ana akış -----------------------------
def main():
    cfg = {**DEFAULTS, **EXPERIMENTS[ACTIVE], "exp_name": ACTIVE}
    concept = cfg["concept"]
    pname, ylabel, tlabel = LABELS[concept]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)

    H = cfg["horizon"]
    h = np.arange(1, H + 1)
    vals = cfg["values"]
    fig, axes = plt.subplots(1, len(vals) + 1, figsize=(4.2 * (len(vals) + 1), 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(vals)))
    results = {}

    print(f"== {ACTIVE} | {concept} | {cfg['model']} | mu={cfg['mu']} | preprocess={cfg['preprocess']}")
    for i, v in enumerate(vals):
        series = make_series(concept, v, cfg["n_series"], cfg["context_length"], cfg["mu"], cfg["sigma"], rng)
        samples = forecast(pipe, series, cfg)
        model, theory = metric(concept, v, series, samples, cfg)
        results[str(v)] = {
            "model": model.round(4).tolist(),
            "theory": theory.round(4).tolist(),
            "mean_abs_error": float(np.abs(model - theory).mean()),
        }
        print(f"{pname}={v:<5} model (h=1,10,{H}): {model[0]:.2f} {model[9]:.2f} {model[-1]:.2f}   "
              f"teori: {theory[0]:.2f} {theory[9]:.2f} {theory[-1]:.2f}   "
              f"ortalama mutlak hata: {results[str(v)]['mean_abs_error']:.3f}")

        # örnek seri paneli
        ax = axes[i]
        median = np.median(samples, axis=1)
        q10, q90 = np.quantile(samples, [0.1, 0.9], axis=1)
        k = int(np.argmax(np.abs(series[:, -1] - cfg["mu"]))) if concept == "mean_reversion" else 0
        tail = 60
        ax.plot(np.arange(-tail + 1, 1), series[k, -tail:], color="0.3", lw=1, label="geçmiş")
        ax.fill_between(h, q10[k], q90[k], color=colors[i], alpha=0.25, label="Chronos %10-%90")
        ax.plot(h, median[k], color=colors[i], lw=2, label="Chronos medyan")
        ax.plot(h, theory_mean(concept, v, series[k, -1], h, cfg), "k--", lw=1.2, label="teorik beklenti")
        if concept == "volatility":
            t_half = 1.2816 * v * np.sqrt(h)
            ax.plot(h, series[k, -1] + t_half, "k:", lw=1)
            ax.plot(h, series[k, -1] - t_half, "k:", lw=1, label="teorik %10-%90")
        title = f"{pname} = {v}" + ("  (random walk)" if concept == "mean_reversion" and v == 1 else "")
        ax.set_title(title)
        ax.set_xlabel("zaman")
        if i == 0:
            ax.legend(fontsize=7, loc="best")

        # özet panel
        axes[-1].plot(h, model, color=colors[i], lw=2, label=f"model {pname}={v}")
        axes[-1].plot(h, theory, color=colors[i], lw=1, ls="--")

    axes[-1].set_title(f"{ylabel}\ndüz = model, kesikli = {tlabel}", fontsize=9)
    axes[-1].set_xlabel("horizon (ufuk) h")
    axes[-1].legend(fontsize=7)
    fig.suptitle(f"{ACTIVE} | {cfg['model']} | mu={cfg['mu']} | preprocess={cfg['preprocess']}", fontsize=10)
    fig.tight_layout()

    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{ACTIVE}.png", dpi=150)
    with open(f"results/{ACTIVE}.json", "w") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{ACTIVE}.png")


if __name__ == "__main__":
    main()
