"""
Deney 1: Chronos mean reversion'ı (ortalamaya dönüş) doğru tahmin ediyor mu?

AR(1) serileri:   x_t = mu + rho * (x_{t-1} - mu) + sigma * eps_t
- rho < 1  -> fiyat ortalamaya (mu) geri döner
- rho = 1  -> random walk (rastgele yürüyüş), geri dönüş yok

Teori: h adım sonra beklenen sapma  E[x_{T+h} - mu] = rho^h * (x_T - mu)
Yani "reversion slope" (geri dönüş eğimi) teoride rho^h olmalı.
Chronos'un tahmininden aynı eğimi ölçüp teoriyle karşılaştırıyoruz.

Çalıştırma: PyCharm'da bu dosyaya sağ tık -> Run, ya da terminalde: python run_experiment.py
Her denemede aşağıdaki CONFIG'te bir şeyi değiştir ve exp_name'i güncelle.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

# ============================ CONFIG ============================
CONFIG = {
    "exp_name": "exp1_baseline",           # her denemede değiştir: exp2_..., exp3_...
    "model": "amazon/chronos-t5-tiny",     # sonra: chronos-t5-mini, chronos-t5-small
    "device": "cpu",                       # Mac'te "mps" de denenebilir
    "rhos": [0.0, 0.5, 0.9, 1.0],          # 1.0 = random walk (rastgele yürüyüş)
    "mu": 100.0,                           # ortalama seviye (fiyat gibi)
    "sigma": 1.0,                          # gürültü büyüklüğü
    "context_length": 200,                 # modele verilen geçmiş uzunluğu
    "horizon": 30,                         # kaç adım ileri tahmin
    "n_series": 30,                        # her rho için kaç seri
    "num_samples": 50,                     # Chronos'un örneklediği gelecek sayısı
    "seed": 0,
}
# ===============================================================


def make_ar1(rho, n_series, length, mu, sigma, rng):
    """AR(1) serileri üretir. rho=1 ise random walk (rastgele yürüyüş), mu'dan başlar."""
    x = np.empty((n_series, length))
    if rho < 1:
        stat_sd = sigma / np.sqrt(1 - rho**2)          # durağan dağılımın std'si
        x[:, 0] = mu + stat_sd * rng.standard_normal(n_series)
    else:
        x[:, 0] = mu
    for t in range(1, length):
        x[:, t] = mu + rho * (x[:, t - 1] - mu) + sigma * rng.standard_normal(n_series)
    return x


def reversion_slope(forecast_median, last_values, mu):
    """
    Her ufuk h için: (tahmin - mu) = eğim * (son değer - mu) regresyonu (sabitsiz).
    Teoride eğim = rho^h.
    """
    d0 = last_values - mu                               # (n_series,)
    dev = forecast_median - mu                          # (n_series, horizon)
    return (dev * d0[:, None]).sum(0) / (d0**2).sum()


def main():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(
        cfg["model"], device_map=cfg["device"], torch_dtype=torch.float32
    )

    H = cfg["horizon"]
    h = np.arange(1, H + 1)
    results = {}

    fig, axes = plt.subplots(1, len(cfg["rhos"]) + 1, figsize=(4.2 * (len(cfg["rhos"]) + 1), 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(cfg["rhos"])))

    for i, rho in enumerate(cfg["rhos"]):
        series = make_ar1(rho, cfg["n_series"], cfg["context_length"], cfg["mu"], cfg["sigma"], rng)
        context = torch.tensor(series, dtype=torch.float32)

        samples = pipe.predict(context, prediction_length=H, num_samples=cfg["num_samples"])
        samples = samples.numpy()                       # (n_series, num_samples, H)
        median = np.median(samples, axis=1)
        q10, q90 = np.quantile(samples, [0.1, 0.9], axis=1)

        slope_model = reversion_slope(median, series[:, -1], cfg["mu"])
        slope_theory = rho**h
        results[str(rho)] = {
            "slope_model": slope_model.round(4).tolist(),
            "slope_theory": slope_theory.round(4).tolist(),
            "mean_abs_error": float(np.abs(slope_model - slope_theory).mean()),
        }
        print(f"rho={rho:<4}  model eğim (h=1,10,{H}): "
              f"{slope_model[0]:.2f} {slope_model[9]:.2f} {slope_model[-1]:.2f}   "
              f"teori: {slope_theory[0]:.2f} {slope_theory[9]:.2f} {slope_theory[-1]:.2f}")

        # Sol paneller: tek bir örnek seri + tahmin
        ax = axes[i]
        k = int(np.argmax(np.abs(series[:, -1] - cfg["mu"])))    # ortalamadan en uzak biten seriyi seç
        tail = 60
        t_ctx = np.arange(-tail + 1, 1)
        ax.plot(t_ctx, series[k, -tail:], color="0.3", lw=1, label="geçmiş")
        ax.fill_between(h, q10[k], q90[k], color=colors[i], alpha=0.25, label="Chronos %10-%90")
        ax.plot(h, median[k], color=colors[i], lw=2, label="Chronos medyan")
        true_mean = cfg["mu"] + rho**h * (series[k, -1] - cfg["mu"])
        ax.plot(h, true_mean, "k--", lw=1.2, label="teorik beklenti")
        ax.axhline(cfg["mu"], color="0.6", lw=0.8, ls=":")
        ax.set_title(f"rho = {rho}" + ("  (random walk)" if rho == 1 else ""))
        ax.set_xlabel("zaman")
        if i == 0:
            ax.legend(fontsize=7, loc="best")

        # Sağ panel: reversion slope (geri dönüş eğimi)
        axes[-1].plot(h, slope_model, color=colors[i], lw=2, label=f"model rho={rho}")
        axes[-1].plot(h, slope_theory, color=colors[i], lw=1, ls="--")

    axes[-1].axhline(1, color="0.5", lw=1, ls=":", label="naive (yarın = bugün)")
    axes[-1].set_title("Reversion slope (geri dönüş eğimi)\ndüz = model, kesikli = teori")
    axes[-1].set_xlabel("horizon (ufuk) h")
    axes[-1].set_ylim(-0.2, 1.3)
    axes[-1].legend(fontsize=7)

    fig.suptitle(f"{cfg['exp_name']}  |  {cfg['model']}  |  bağlam (context)={cfg['context_length']}", fontsize=10)
    fig.tight_layout()

    os.makedirs("results/figures", exist_ok=True)
    fig_path = f"results/figures/{cfg['exp_name']}.png"
    fig.savefig(fig_path, dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nKaydedildi: {fig_path}")


if __name__ == "__main__":
    main()
