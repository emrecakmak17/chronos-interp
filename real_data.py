"""
Deney 14: Gerçek veri – katman 0, head 2 gerçek piyasada işe yarıyor mu?

Deneme 12: k0h2 kapatılınca sentetik AR(1)'de model ortalamaya teorideki hızla dönüyor. Hipotezimiz:
bu yerel head tahmini "kalıcılığa" (random walk'a) çekiyor; gerçek fiyatlar random walk'a yakın olduğu için
gerçek piyasada bu head YARARLI bir ön kabul (prior) olabilir. Burada bunu test ediyoruz.

Veri: günlük kapanış fiyatları (Yahoo Finance, yfinance paketi).
  - SPY (S&P 500 ETF), AAPL, XU100.IS (BIST 100), EURUSD=X : random walk'a yakın fiyatlar
  - ^VIX (oynaklık endeksi) : bilinen ORTALAMAYA DÖNEN bir seri (karşılaştırma)
yfinance çalışmazsa: data/<ticker>.csv (Date, Close sütunları) dosyalarından okunur.

Her seri için rastgele 60 pencere: 200 gün geçmiş, 10 gün tahmin.
Koşullar: normal · k0h2 mean ablation · k0h2 zero ablation · kontrol: k0h1 mean ablation (rastgele seçilmiş komşu head)
Ölçüler:
  - Göreli hata = medyan tahminin MAE'si / naive (son değeri tekrar et) tahminin MAE'si. < 1: naive'den iyi.
  - Kapsama = gerçek değerin %10–%90 aralığına düşme oranı (ideal %80).
Beklenti (hipotez doğruysa): fiyatlarda k0h2 kapatılınca hata ARTAR; VIX'te ise azalabilir.

Kurulum: pip install yfinance  (PyCharm: Python Interpreter -> + -> yfinance)
Çalıştırma: sağ tık -> Run. Süre: 5–15 dakika. İnternet gerekir (ilk indirme için).
"""

import json
import os

import numpy as np
import torch

from head_ablation import HeadAblator

CONFIG = {
    "exp_name": "exp14_real_data",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "tickers": ["SPY", "AAPL", "XU100.IS", "EURUSD=X", "^VIX"],
    "start": "2012-01-01",
    "end": "2025-12-01",
    "context_length": 200,
    "horizon": 10,
    "n_windows": 60,
    "n_reference": 60,      # mean ablation ortalaması için ayrı pencereler
    "num_samples": 30,
    "predict_batch": 20,
    "conditions": [["normal", None], ["k0h2 mean", [0, 2, "mean"]], ["k0h2 zero", [0, 2, "zero"]],
                   ["k0h1 mean (kontrol)", [0, 1, "mean"]]],
    "seed": 0,
    "plot_only": False,     # True: modeli çalıştırmadan results/exp14_real_data.json'dan sadece grafiği çiz
}


def load_close(ticker, cfg):
    path = os.path.join("data", f"{ticker}.csv")
    try:
        import yfinance as yf
        df = yf.download(ticker, start=cfg["start"], end=cfg["end"], progress=False, auto_adjust=True)
        close = np.asarray(df["Close"]).astype(float).ravel()
        close = close[~np.isnan(close)]
        if len(close) > 300:
            os.makedirs("data", exist_ok=True)
            np.savetxt(path, close, delimiter=",", header="Close", comments="")
            return close
    except Exception as e:
        print(f"  yfinance hatası ({ticker}): {e}")
    if os.path.exists(path):
        import csv
        with open(path) as f:
            rows = list(csv.DictReader(f))
        return np.array([float(r["Close"]) for r in rows if r["Close"] not in ("", "null")])
    raise RuntimeError(f"{ticker} için veri yok: yfinance kur ya da {path} dosyasını ekle")


def windows(close, cfg, rng, n):
    L, H = cfg["context_length"], cfg["horizon"]
    starts = rng.choice(len(close) - L - H, size=n, replace=False)
    ctx = np.stack([close[s:s + L] for s in starts])
    fut = np.stack([close[s + L:s + L + H] for s in starts])
    return ctx, fut


@torch.no_grad()
def forecast(pipe, ctx, cfg):
    torch.manual_seed(cfg["seed"])
    out = []
    for i in range(0, len(ctx), cfg["predict_batch"]):
        out.append(pipe.predict(torch.tensor(ctx[i:i + cfg["predict_batch"]], dtype=torch.float32),
                                prediction_length=cfg["horizon"], num_samples=cfg["num_samples"]).numpy())
    return np.concatenate(out)          # (n, samples, H)


def plot(results, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"SPY": "SPY", "AAPL": "AAPL", "XU100.IS": "BIST 100", "EURUSD=X": "EUR/USD", "^VIX": "VIX"}
    tickers = list(results)
    conds = [c for c, _ in cfg["conditions"]]
    colors = ["#1b2a4a", "#e08a2c", "#b5482b", "#9aa0a8"]
    x = np.arange(len(tickers))
    w = 0.8 / len(conds)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, title, ref in [(axes[0], "coverage", "%10–%90 aralığının kapsaması (ideal %80)", 0.8),
                                (axes[1], "rel_error", "Göreli hata (MAE / naive MAE, < 1 daha iyi)", 1.0)]:
        for j, c in enumerate(conds):
            vals = [results[t][c][key] for t in tickers]
            ax.bar(x + (j - (len(conds) - 1) / 2) * w, vals, w, color=colors[j % len(colors)], label=c)
        ax.axhline(ref, color="black", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([names.get(t, t) for t in tickers])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"%{v * 100:.0f}"))
    lo = min(results[t][c]["rel_error"] for t in tickers for c in conds)
    axes[1].set_ylim(min(0.8, lo - 0.05), None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="lower center", ncol=len(conds))
    fig.suptitle(f"Deneme 14: gerçek veride k0h2 ablation ({cfg['n_windows']} pencere, "
                 f"{cfg['context_length']} gün → {cfg['horizon']} gün)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs("results/figures", exist_ok=True)
    out = f"results/figures/{cfg['exp_name']}.png"
    fig.savefig(out, dpi=150)
    print(f"Grafik kaydedildi: {out}")


def main():
    cfg = CONFIG
    if cfg["plot_only"]:
        with open(f"results/{cfg['exp_name']}.json") as f:
            plot(json.load(f)["results"], cfg)
        return
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    abl = HeadAblator(pipe.model.model.encoder)
    rng = np.random.default_rng(cfg["seed"])
    results = {}
    print(f"== {cfg['exp_name']} | {cfg['model']} | pencere: {cfg['context_length']} gün geçmiş, {cfg['horizon']} gün tahmin")
    for tk in cfg["tickers"]:
        close = load_close(tk, cfg)
        ctx, fut = windows(close, cfg, rng, cfg["n_windows"])
        ref, _ = windows(close, cfg, rng, cfg["n_reference"])
        abl.means = abl.compute_means(pipe, ref, cfg["n_reference"])
        naive_mae = np.abs(fut - ctx[:, -1:]).mean()
        res = {}
        for name, target in cfg["conditions"]:
            abl.target = None if target is None else tuple(target)
            s = forecast(pipe, ctx, cfg)
            abl.target = None
            med = np.median(s, axis=1)
            q10, q90 = np.quantile(s, [0.1, 0.9], axis=1)
            rel = np.abs(fut - med).mean() / naive_mae
            cov = ((fut >= q10) & (fut <= q90)).mean()
            # ortalamaya dönüş eğilimi: tahmin, son değerden pencere ortalamasına doğru ne kadar gidiyor?
            pull = ((med[:, -1] - ctx[:, -1]) * (ctx.mean(1) - ctx[:, -1])).sum() / ((ctx.mean(1) - ctx[:, -1]) ** 2).sum()
            res[name] = {"rel_error": float(rel), "coverage": float(cov), "pull_to_mean": float(pull)}
        results[tk] = res
        print(f"\n{tk}  ({len(close)} gün)")
        print(f"  {'koşul':<22}{'göreli hata':>13}{'kapsama':>10}{'ortalamaya çekim':>19}")
        for name, r in res.items():
            print(f"  {name:<22}{r['rel_error']:>13.3f}{r['coverage']:>10.1%}{r['pull_to_mean']:>19.3f}")
    print("\nGöreli hata < 1: naive (son değer) tahminden iyi. Kapsama ideali %80.")
    print("Ortalamaya çekim: 0 = son değerde kalıyor (random walk), 1 = pencere ortalamasına tam dönüyor.")
    os.makedirs("results", exist_ok=True)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nKaydedildi: results/{cfg['exp_name']}.json")
    plot(results, cfg)


if __name__ == "__main__":
    main()
