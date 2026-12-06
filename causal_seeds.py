"""
Deney 10: Deneme 7'yi (ρ steering + INLP) 5 farklı seed ile tekrarla -> ortalama ± std.

Deneme 7'nin sınırlaması: tek seed. λ = 0 tabanı bile Deneme 3'ten farklıydı (0.51 vs 0.70),
yani örnekleme belirsizliği büyük. Burada her seed'de HER ŞEY yeniden çekilir:
yön verisi, test serileri, rastgele kontrol yönü, INLP verisi ve tahmin örneklemesi.
Soru: "ρ yönü yeterli ama gerekli değil" sonucu seed'ler arasında sağlam mı?

λ = 4 çıkarıldı (Deneme 7'de rastgele yön de etkiliydi -> yorumlanamaz bölge), süre kısalsın diye.
Fonksiyonlar causal.py'den alınır. Çalıştırma: sağ tık -> Run. Süre: Deneme 7'nin yaklaşık 4-5 katı.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from causal import (EncoderEdit, inlp, make_ar1, pooled_encoder_output, probe_r2,
                    random_projection, reversion_slope, standardize)

CONFIG = {
    "exp_name": "exp10_causal_seeds",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "context_length": 200,
    "horizon": 30,
    "num_samples": 30,
    "n_direction": 200,
    "n_test": 100,
    "lambdas": [0.0, 0.5, 1.0, 2.0],
    "inlp_iterations": 20,
    "batch_size": 100,
    "predict_batch": 20,
    "seeds": [0, 1, 2, 3, 4],
}


def run_seed(pipe, edit, cfg, seed):
    c = dict(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    L, mu, sg, n = c["context_length"], c["mu"], c["sigma"], c["n_direction"]
    out = {}

    Z05 = pooled_encoder_output(pipe, standardize(make_ar1(np.full(n, 0.5), L, mu, sg, rng))[0], c["batch_size"])
    Z10 = pooled_encoder_output(pipe, standardize(make_ar1(np.full(n, 1.0), L, mu, sg, rng))[0], c["batch_size"])
    d = torch.tensor(Z05.mean(0) - Z10.mean(0), dtype=torch.float32)
    r = torch.randn_like(d)
    r = r / r.norm() * d.norm()

    test09 = make_ar1(np.full(c["n_test"], 0.9), L, mu, sg, rng)
    out["real"], out["random"] = [], []
    for lam in c["lambdas"]:
        edit.fn = lambda hs, lam=lam: hs + lam * d
        real = reversion_slope(pipe, test09, c)
        edit.fn = lambda hs, lam=lam: hs + lam * r
        rand = reversion_slope(pipe, test09, c)
        edit.fn = None
        out["real"].append([float(real[9]), float(real[-1])])
        out["random"].append([float(rand[9]), float(rand[-1])])

    k = c["inlp_iterations"]
    rho_fit = rng.uniform(0, 1, 2 * n)
    X_fit = pooled_encoder_output(pipe, standardize(make_ar1(rho_fit, L, mu, sg, rng))[0], c["batch_size"])
    P, center = inlp(X_fit, rho_fit, k, seed)
    Pr = random_projection(X_fit.shape[1], k, rng)
    out["r2"] = [probe_r2(X_fit, rho_fit, seed),
                 probe_r2((X_fit - center) @ P + center, rho_fit, seed),
                 probe_r2((X_fit - center) @ Pr + center, rho_fit, seed)]
    Pt, Prt, ct = (torch.tensor(M, dtype=torch.float32) for M in (P, Pr, center))
    test05 = make_ar1(np.full(c["n_test"], 0.5), L, mu, sg, rng)
    out["amnesic"] = {}
    for name, fn in {"normal": None, "inlp": lambda hs: (hs - ct) @ Pt + ct,
                     "random": lambda hs: (hs - ct) @ Prt + ct}.items():
        edit.fn = fn
        sl = reversion_slope(pipe, test05, c)
        edit.fn = None
        out["amnesic"][name] = [float(sl[0]), float(sl[9]), float(sl[-1])]
    return out


def ms(values):
    a = np.asarray(values)
    return a.mean(0), a.std(0)


def main():
    cfg = CONFIG
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    edit = EncoderEdit(pipe.model.model.encoder)
    runs = []
    for s in cfg["seeds"]:
        print(f"seed {s} ...", flush=True)
        runs.append(run_seed(pipe, edit, cfg, s))
        a = runs[-1]
        print(f"   steering λ=0.5 ρ yönü h=10: {a['real'][1][0]:.2f} | INLP R² {a['r2'][1]:.2f} | "
              f"INLP slope h=1 {a['amnesic']['inlp'][0]:.2f}", flush=True)

    n = len(runs)
    print(f"\n== {cfg['exp_name']} | {cfg['model']} | {n} seed, ortalama ± std")
    print("\nA) STEERING (ρ = 0.9, reversion slope; teori h=10: 0.35, h=30: 0.04)")
    print(f"{'λ':<6}{'ρ yönü h=10':>16}{'ρ yönü h=30':>16}{'rastgele h=10':>17}{'rastgele h=30':>17}")
    real_m, real_s = ms([r["real"] for r in runs])
    rand_m, rand_s = ms([r["random"] for r in runs])
    for i, lam in enumerate(cfg["lambdas"]):
        print(f"{lam:<6}{real_m[i,0]:>10.2f} ±{real_s[i,0]:.2f}{real_m[i,1]:>10.2f} ±{real_s[i,1]:.2f}"
              f"{rand_m[i,0]:>11.2f} ±{rand_s[i,0]:.2f}{rand_m[i,1]:>11.2f} ±{rand_s[i,1]:.2f}")

    r2_m, r2_s = ms([r["r2"] for r in runs])
    print(f"\nB) AMNESIC SİLME – probe R² (ρ): önce {r2_m[0]:.2f} ±{r2_s[0]:.2f}, "
          f"INLP {r2_m[1]:.2f} ±{r2_s[1]:.2f}, rastgele {r2_m[2]:.2f} ±{r2_s[2]:.2f}")
    print("   ρ = 0.5, reversion slope h=1 / h=10 / h=30 (teori 0.50 / 0.00 / 0.00)")
    am = {}
    for name in ["normal", "inlp", "random"]:
        m, s = ms([r["amnesic"][name] for r in runs])
        am[name] = (m, s)
        print(f"   {name:<8}" + " / ".join(f"{m[j]:.2f} ±{s[j]:.2f}" for j in range(3)))

    # eşleştirilmiş fark: INLP - normal, h=1 (her seed'de aynı seriler ve aynı örnekleme)
    diff = np.array([r["amnesic"]["inlp"][0] - r["amnesic"]["normal"][0] for r in runs])
    print(f"\n   Eşleştirilmiş fark (INLP − normal, h=1): {diff.mean():+.2f} ±{diff.std():.2f}  "
          f"(negatif: silince daha HIZLI dönüyor)")

    lams = np.array(cfg["lambdas"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(lams, real_m[:, 0], yerr=real_s[:, 0], marker="o", lw=2, capsize=3, label="ρ yönü, h=10")
    ax[0].errorbar(lams, rand_m[:, 0], yerr=rand_s[:, 0], marker="o", ls="--", color="0.5", capsize=3, label="rastgele yön, h=10")
    ax[0].axhline(0.9**10, color="k", ls=":", lw=1, label="teori h=10 (0.35)")
    ax[0].set_xlabel("λ (steering gücü)")
    ax[0].set_ylabel("reversion slope")
    ax[0].set_title(f"A) Steering, ρ = 0.9 ({n} seed)", fontsize=10)
    ax[0].legend(fontsize=7)
    x = np.arange(3)
    for j, (name, lab) in enumerate([("normal", "müdahale yok"), ("inlp", "INLP ile ρ silindi"), ("random", "rastgele silme")]):
        m, s = am[name]
        ax[1].bar(x + (j - 1) * 0.27, m, 0.27, yerr=s, capsize=3, label=lab)
    ax[1].plot(x, [0.5, 0, 0], "k_", ms=30, mew=2, label="teori")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["h = 1", "h = 10", "h = 30"])
    ax[1].set_ylabel("reversion slope")
    ax[1].set_title(f"B) Amnesic silme, ρ = 0.5 ({n} seed)", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | ortalama ± std", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "runs": runs}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
