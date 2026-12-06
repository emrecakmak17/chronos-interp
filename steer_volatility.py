"""
Deney 11: Causal test – encoder'daki σ (oynaklık) bilgisi tahmin aralığını nedensel olarak etkiliyor mu?

Deneme 4: Yüksek σ'da tahmin aralığı fazla dar (σ = 2: gerçeğin %81'i, σ = 4: %66'sı).
Deneme 8: Encoder σ = 2 ile 4'ü %99.5 ayırt ediyor. -> Bilgi var; kullanılıyor mu?
Deneme 7'deki ρ protokolünün σ versiyonu:

A) STEERING: d = ort(encoder çıktısı | σ = 4) - ort(encoder çıktısı | σ = 2).
   σ = 2 serilerine λ·d eklenir. Aralık genişliyor mu, teoriye (oran = 1) yaklaşıyor mu?
   Kontrol: aynı büyüklükte rastgele yön. Referans: müdahalesiz σ = 4 serilerinin aralığı.
B) AMNESIC SİLME (INLP): log σ'yu okuyan 20 yön silinir.
   σ = 1 ve σ = 4 serilerinde aralık genişliği hâlâ σ ile ölçekleniyor mu?
   (Normalde genişlik oranı σ4/σ1 teoride 4.) Kontrol: rastgele 20 yön silme.

Metrik: aralık oranı = ort(%10-%90 genişliği) / (2·1.2816·σ·√h). Teori: 1.
Seriler standardize EDİLMEZ (Deneme 4 ve 8 gibi, seviye 100). 3 seed, ortalama ± std.
Fonksiyonlar causal.py'den alınır. Çalıştırma: sağ tık -> Run.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from causal import EncoderEdit, inlp, pooled_encoder_output, probe_r2, random_projection

CONFIG = {
    "exp_name": "exp11_steer_volatility",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "context_length": 200,
    "horizon": 30,
    "num_samples": 30,
    "n_direction": 200,
    "n_test": 100,
    "lambdas": [0.0, 0.5, 1.0, 2.0],
    "inlp_iterations": 20,
    "batch_size": 100,
    "predict_batch": 20,
    "seeds": [0, 1, 2],
}


def random_walk(sigmas, length, mu, rng):
    sigmas = np.asarray(sigmas, float)
    inc = sigmas[:, None] * rng.standard_normal((len(sigmas), length - 1))
    return mu + np.concatenate([np.zeros((len(sigmas), 1)), np.cumsum(inc, axis=1)], axis=1)


@torch.no_grad()
def interval_width(pipe, raw, cfg, seed):
    """Ortalama %10-%90 aralık genişliği, h = 1..H."""
    torch.manual_seed(seed)   # eşleştirilmiş örnekleme
    out = []
    for i in range(0, len(raw), cfg["predict_batch"]):
        out.append(pipe.predict(torch.tensor(raw[i:i + cfg["predict_batch"]], dtype=torch.float32),
                                prediction_length=cfg["horizon"], num_samples=cfg["num_samples"]).numpy())
    s = np.concatenate(out)
    q10, q90 = np.quantile(s, [0.1, 0.9], axis=1)
    return (q90 - q10).mean(0)


def theory_width(sigma, H):
    return 2 * 1.2816 * sigma * np.sqrt(np.arange(1, H + 1))


def run_seed(pipe, edit, cfg, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    L, mu, n, H = cfg["context_length"], cfg["mu"], cfg["n_direction"], cfg["horizon"]
    h10, h30 = 9, H - 1
    out = {}

    Z2 = pooled_encoder_output(pipe, random_walk(np.full(n, 2.0), L, mu, rng), cfg["batch_size"])
    Z4 = pooled_encoder_output(pipe, random_walk(np.full(n, 4.0), L, mu, rng), cfg["batch_size"])
    d = torch.tensor(Z4.mean(0) - Z2.mean(0), dtype=torch.float32)
    r = torch.randn_like(d)
    r = r / r.norm() * d.norm()

    # A) steering, σ = 2
    test2 = random_walk(np.full(cfg["n_test"], 2.0), L, mu, rng)
    test4 = random_walk(np.full(cfg["n_test"], 4.0), L, mu, rng)
    th2 = theory_width(2.0, H)
    out["real"], out["random"] = [], []
    for lam in cfg["lambdas"]:
        edit.fn = lambda hs, lam=lam: hs + lam * d
        w_real = interval_width(pipe, test2, cfg, seed) / th2
        edit.fn = lambda hs, lam=lam: hs + lam * r
        w_rand = interval_width(pipe, test2, cfg, seed) / th2
        edit.fn = None
        out["real"].append([float(w_real[h10]), float(w_real[h30])])
        out["random"].append([float(w_rand[h10]), float(w_rand[h30])])
    # referans: σ = 4 serilerine müdahalesiz verilen aralık, σ = 2 teorisine göre
    w4 = interval_width(pipe, test4, cfg, seed) / th2
    out["sigma4_ref"] = [float(w4[h10]), float(w4[h30])]

    # B) INLP: log σ silinir
    k = cfg["inlp_iterations"]
    sig_fit = np.exp(rng.uniform(np.log(0.25), np.log(4.0), 2 * n))
    X_fit = pooled_encoder_output(pipe, random_walk(sig_fit, L, mu, rng), cfg["batch_size"])
    y = np.log(sig_fit)
    P, center = inlp(X_fit, y, k, seed)
    Pr = random_projection(X_fit.shape[1], k, rng)
    out["r2"] = [probe_r2(X_fit, y, seed),
                 probe_r2((X_fit - center) @ P + center, y, seed),
                 probe_r2((X_fit - center) @ Pr + center, y, seed)]
    Pt, Prt, ct = (torch.tensor(M, dtype=torch.float32) for M in (P, Pr, center))
    test1 = random_walk(np.full(cfg["n_test"], 1.0), L, mu, rng)
    test4b = random_walk(np.full(cfg["n_test"], 4.0), L, mu, rng)
    out["amnesic"] = {}
    for name, fn in {"normal": None, "inlp": lambda hs: (hs - ct) @ Pt + ct,
                     "random": lambda hs: (hs - ct) @ Prt + ct}.items():
        edit.fn = fn
        w1 = interval_width(pipe, test1, cfg, seed)
        w4b = interval_width(pipe, test4b, cfg, seed)
        edit.fn = None
        out["amnesic"][name] = {
            "ratio_s1": [float((w1 / theory_width(1.0, H))[h10]), float((w1 / theory_width(1.0, H))[h30])],
            "ratio_s4": [float((w4b / theory_width(4.0, H))[h10]), float((w4b / theory_width(4.0, H))[h30])],
            "scaling": [float(w4b[h10] / w1[h10]), float(w4b[h30] / w1[h30])],   # teori 4
        }
    return out


def ms(v):
    a = np.asarray(v)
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
    n = len(runs)

    print(f"\n== {cfg['exp_name']} | {cfg['model']} | {n} seed, ortalama ± std")
    print("\nA) STEERING (σ = 2 serileri, aralık oranı h=10 / h=30; teori 1.00)")
    real_m, real_s = ms([r["real"] for r in runs])
    rand_m, rand_s = ms([r["random"] for r in runs])
    ref_m, ref_s = ms([r["sigma4_ref"] for r in runs])
    print(f"{'λ':<6}{'σ yönü h=10':>16}{'σ yönü h=30':>16}{'rastgele h=10':>17}{'rastgele h=30':>17}")
    for i, lam in enumerate(cfg["lambdas"]):
        print(f"{lam:<6}{real_m[i,0]:>10.2f} ±{real_s[i,0]:.2f}{real_m[i,1]:>10.2f} ±{real_s[i,1]:.2f}"
              f"{rand_m[i,0]:>11.2f} ±{rand_s[i,0]:.2f}{rand_m[i,1]:>11.2f} ±{rand_s[i,1]:.2f}")
    print(f"Referans: müdahalesiz σ = 4 serileri (σ = 2 teorisine göre): {ref_m[0]:.2f} / {ref_m[1]:.2f}")

    r2_m, r2_s = ms([r["r2"] for r in runs])
    print(f"\nB) AMNESIC SİLME – probe R² (log σ): önce {r2_m[0]:.2f}, INLP {r2_m[1]:.2f} ±{r2_s[1]:.2f}, "
          f"rastgele {r2_m[2]:.2f}")
    print("   h=10 / h=30:  aralık oranı σ=1  |  aralık oranı σ=4  |  genişlik σ4/σ1 (teori 4.0)")
    am = {}
    for name in ["normal", "inlp", "random"]:
        row = {}
        for key in ["ratio_s1", "ratio_s4", "scaling"]:
            row[key] = ms([r["amnesic"][name][key] for r in runs])
        am[name] = row
        f = lambda key: f"{row[key][0][0]:.2f} / {row[key][0][1]:.2f}"
        print(f"   {name:<8}{f('ratio_s1'):>14}   |  {f('ratio_s4'):>12}     |  {f('scaling')}")

    lams = np.array(cfg["lambdas"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(lams, real_m[:, 1], yerr=real_s[:, 1], marker="o", lw=2, capsize=3, label="σ yönü, h=30")
    ax[0].errorbar(lams, rand_m[:, 1], yerr=rand_s[:, 1], marker="o", ls="--", color="0.5", capsize=3, label="rastgele yön, h=30")
    ax[0].axhline(1.0, color="k", ls=":", lw=1, label="teori (doğru aralık)")
    ax[0].axhline(ref_m[1], color="C3", ls="-.", lw=1, label="müdahalesiz σ = 4 serisi")
    ax[0].set_xlabel("λ (steering gücü)")
    ax[0].set_ylabel("aralık oranı (σ = 2)")
    ax[0].set_title(f"A) Steering, σ = 2 serileri ({n} seed)", fontsize=10)
    ax[0].legend(fontsize=7)
    x = np.arange(2)
    for j, (name, lab) in enumerate([("normal", "müdahale yok"), ("inlp", "INLP ile σ silindi"), ("random", "rastgele silme")]):
        m, s = am[name]["scaling"]
        ax[1].bar(x + (j - 1) * 0.27, m, 0.27, yerr=s, capsize=3, label=lab)
    ax[1].axhline(4.0, color="k", ls=":", lw=1, label="teori (4×)")
    ax[1].axhline(1.0, color="0.7", lw=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["h = 10", "h = 30"])
    ax[1].set_ylabel("aralık genişliği σ=4 / σ=1")
    ax[1].set_title(f"B) Amnesic silme: aralık hâlâ σ ile ölçekleniyor mu? ({n} seed)", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | seviye 100, standardizasyon yok", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "runs": runs}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
