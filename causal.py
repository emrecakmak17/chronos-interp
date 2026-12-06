"""
Deney 7: Causal test – encoder'daki rho bilgisi tahmini nedensel olarak etkiliyor mu?

Deneme 6: Encoder rho = 0.9 ile random walk'u %95.7 ayırt ediyor, ama davranışta model rho = 0.9'u
neredeyse random walk gibi tahmin ediyor. Şimdi encoder çıktısına (decoder'ın gördüğü şeye) müdahale ediyoruz.

A) STEERING (Wiliński vd., 2025):
   Yön d = ortalama(encoder çıktısı | rho = 0.5) - ortalama(encoder çıktısı | rho = 1.0)
   rho = 0.9 serilerinde encoder çıktısının her token'ına lambda * d eklenir.
   Soru: lambda arttıkça tahmin ortalamaya daha hızlı dönüyor mu (reversion slope düşüyor mu)?
   Kontrol: Aynı büyüklükte RASTGELE yön.

B) AMNESIC SİLME (Elazar vd., 2021 – INLP):
   rho'yu okuyan lineer yönler tekrar tekrar bulunup encoder çıktısından çıkarılır.
   rho = 0.5 serilerinde: bilgi silinince model ortalamaya dönmeyi bırakıyor mu (slope 1'e mi yaklaşıyor)?
   Kontrol: Aynı sayıda RASTGELE yönü silmek.

Metrik: reversion slope (geri dönüş eğimi), h = 10 ve h = 30. Teori: rho^h.
Seriler exp3 / exp6'daki gibi standardize edilir. Çalıştırma: sağ tık -> Run.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONFIG = {
    "exp_name": "exp7_causal",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "context_length": 200,
    "horizon": 30,
    "num_samples": 30,
    "n_direction": 200,          # yön hesabı için her rho'dan seri sayısı (test serilerinden ayrı)
    "n_test": 100,               # müdahale testinde seri sayısı
    "lambdas": [0.0, 0.5, 1.0, 2.0, 4.0],
    "inlp_iterations": 20,       # silinen yön sayısı
    "batch_size": 100,           # encoder temsilleri için
    "predict_batch": 20,         # tahmin için (bellek: seri × örnek sayısı aynı anda üretiliyor)
    "seed": 0,
}


# ----------------------------- yardımcılar -----------------------------
def make_ar1(rhos, length, mu, sigma, rng):
    rhos = np.asarray(rhos, dtype=float)
    n = len(rhos)
    x = np.empty((n, length))
    eps = rng.standard_normal((n, length))
    sd0 = np.where(rhos < 1, sigma / np.sqrt(np.clip(1 - rhos**2, 1e-12, None)), 0.0)
    x[:, 0] = mu + sd0 * eps[:, 0]
    for t in range(1, length):
        x[:, t] = mu + rhos * (x[:, t - 1] - mu) + sigma * eps[:, t]
    return x


def standardize(x):
    m = x.mean(1, keepdims=True)
    s = x.std(1, keepdims=True) + 1e-8
    return (x - m) / s, m, s


class EncoderEdit:
    """Encoder çıktısını (decoder'ın cross-attention ile okuduğu temsil) değiştiren hook."""

    def __init__(self, encoder):
        self.fn = None
        encoder.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.fn is not None:
            output.last_hidden_state = self.fn(output.last_hidden_state)
        return output


@torch.no_grad()
def pooled_encoder_output(pipe, series, batch_size):
    out = []
    for i in range(0, len(series), batch_size):
        ctx = pipe._prepare_and_validate_context(context=torch.tensor(series[i:i + batch_size], dtype=torch.float32))
        ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
        h = pipe.model.model.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        m = mask.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).numpy())
    return np.concatenate(out)


@torch.no_grad()
def reversion_slope(pipe, raw, cfg):
    """Standardize et, tahmin al, geri çevir, reversion slope'u hesapla (h = 1..H)."""
    z, m, s = standardize(raw)
    torch.manual_seed(cfg["seed"])   # her koşulda aynı rastgele örnekleme -> karşılaştırma eşleştirilmiş olur
    samples = []
    for i in range(0, len(z), cfg["predict_batch"]):
        samples.append(pipe.predict(torch.tensor(z[i:i + cfg["predict_batch"]], dtype=torch.float32),
                                    prediction_length=cfg["horizon"], num_samples=cfg["num_samples"]).numpy())
    samples = np.concatenate(samples) * s[:, :, None] + m[:, :, None]
    median = np.median(samples, axis=1)
    d0 = raw[:, -1] - cfg["mu"]
    return ((median - cfg["mu"]) * d0[:, None]).sum(0) / (d0**2).sum()


def inlp(X, y, iterations, seed):
    """Iterative Nullspace Projection: rho'yu lineer olarak okuyan yönleri bulup sırayla çıkarır."""
    d = X.shape[1]
    P = np.eye(d)
    mean = X.mean(0)
    Xc = X - mean
    for _ in range(iterations):
        w = Ridge(alpha=1.0).fit(Xc @ P, y).coef_
        w = P @ w
        w /= np.linalg.norm(w) + 1e-12
        P = P - np.outer(w, w)
    return P, mean


def random_projection(d, k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return np.eye(d) - Q @ Q.T


def probe_r2(X, y, seed):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    return float(cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=seed), scoring="r2").mean())


# ----------------------------- ana akış -----------------------------
def main():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    edit = EncoderEdit(pipe.model.model.encoder)
    L, H, mu, sg = cfg["context_length"], cfg["horizon"], cfg["mu"], cfg["sigma"]
    h = np.arange(1, H + 1)
    res = {}
    print(f"== {cfg['exp_name']} | {cfg['model']}")

    # ---------- yön verisi (test serilerinden ayrı) ----------
    n = cfg["n_direction"]
    Z05 = pooled_encoder_output(pipe, standardize(make_ar1(np.full(n, 0.5), L, mu, sg, rng))[0], cfg["batch_size"])
    Z10 = pooled_encoder_output(pipe, standardize(make_ar1(np.full(n, 1.0), L, mu, sg, rng))[0], cfg["batch_size"])
    d = torch.tensor(Z05.mean(0) - Z10.mean(0), dtype=torch.float32)
    r = torch.randn_like(d)
    r = r / r.norm() * d.norm()
    res["direction_norm"] = float(d.norm())

    # ---------- A) steering: rho = 0.9 ----------
    test09 = make_ar1(np.full(cfg["n_test"], 0.9), L, mu, sg, rng)
    print("\nA) STEERING  (rho = 0.9 serileri, reversion slope h=10 / h=30; teori 0.35 / 0.04)")
    res["steering"] = {"lambda": cfg["lambdas"], "real": [], "random": []}
    for lam in cfg["lambdas"]:
        edit.fn = lambda hs, lam=lam: hs + lam * d
        real = reversion_slope(pipe, test09, cfg)
        edit.fn = lambda hs, lam=lam: hs + lam * r
        rand = reversion_slope(pipe, test09, cfg)
        edit.fn = None
        res["steering"]["real"].append(real.round(4).tolist())
        res["steering"]["random"].append(rand.round(4).tolist())
        print(f"  lambda={lam:<4}  rho yönü: {real[9]:.2f} / {real[-1]:.2f}    rastgele yön: {rand[9]:.2f} / {rand[-1]:.2f}")

    # ---------- B) amnesic silme: rho = 0.5 ----------
    k = cfg["inlp_iterations"]
    rho_fit = rng.uniform(0, 1, 2 * n)
    X_fit = pooled_encoder_output(pipe, standardize(make_ar1(rho_fit, L, mu, sg, rng))[0], cfg["batch_size"])
    P, center = inlp(X_fit, rho_fit, k, cfg["seed"])
    Pr = random_projection(X_fit.shape[1], k, rng)
    res["amnesic"] = {
        "probe_r2_before": probe_r2(X_fit, rho_fit, cfg["seed"]),
        "probe_r2_after_inlp": probe_r2((X_fit - center) @ P + center, rho_fit, cfg["seed"]),
        "probe_r2_after_random": probe_r2((X_fit - center) @ Pr + center, rho_fit, cfg["seed"]),
    }
    a = res["amnesic"]
    print(f"\nB) AMNESIC SİLME ({k} yön) – probe R² (rho): önce {a['probe_r2_before']:.2f}, "
          f"INLP sonrası {a['probe_r2_after_inlp']:.2f}, rastgele silme sonrası {a['probe_r2_after_random']:.2f}")

    Pt, Prt, ct = (torch.tensor(M, dtype=torch.float32) for M in (P, Pr, center))
    test05 = make_ar1(np.full(cfg["n_test"], 0.5), L, mu, sg, rng)
    conds = {
        "normal": None,
        "inlp": lambda hs: (hs - ct) @ Pt + ct,
        "random": lambda hs: (hs - ct) @ Prt + ct,
    }
    print("   rho = 0.5 serileri, reversion slope h=1 / h=10 / h=30 (teori 0.50 / 0.00 / 0.00)")
    for name, fn in conds.items():
        edit.fn = fn
        sl = reversion_slope(pipe, test05, cfg)
        edit.fn = None
        a[name] = sl.round(4).tolist()
        print(f"   {name:<8} {sl[0]:.2f} / {sl[9]:.2f} / {sl[-1]:.2f}")

    # ---------- grafik ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lams = cfg["lambdas"]
    ax[0].plot(lams, [v[9] for v in res["steering"]["real"]], "o-", lw=2, label="rho yönü, h=10")
    ax[0].plot(lams, [v[-1] for v in res["steering"]["real"]], "s-", lw=2, label="rho yönü, h=30")
    ax[0].plot(lams, [v[9] for v in res["steering"]["random"]], "o--", color="0.5", label="rastgele yön, h=10")
    ax[0].plot(lams, [v[-1] for v in res["steering"]["random"]], "s--", color="0.7", label="rastgele yön, h=30")
    ax[0].axhline(0.9**10, color="k", ls=":", lw=1, label="teori h=10 (0.35)")
    ax[0].axhline(0.9**30, color="k", ls="-.", lw=1, label="teori h=30 (0.04)")
    ax[0].set_xlabel("lambda (steering gücü)")
    ax[0].set_ylabel("reversion slope")
    ax[0].set_title("A) Steering: rho = 0.9 serileri", fontsize=10)
    ax[0].legend(fontsize=7)
    for name, style in [("normal", "-"), ("inlp", "-"), ("random", "--")]:
        ax[1].plot(h, a[name], style, lw=2, label={"normal": "müdahale yok", "inlp": f"INLP ile rho silindi ({k} yön)",
                                                    "random": f"rastgele {k} yön silindi"}[name])
    ax[1].plot(h, 0.5**h, "k:", lw=1, label="teori (0.5^h)")
    ax[1].axhline(1, color="0.7", lw=0.8)
    ax[1].set_xlabel("horizon (ufuk) h")
    ax[1].set_title("B) Amnesic silme: rho = 0.5 serileri", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | encoder çıktısına müdahale", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": res}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
