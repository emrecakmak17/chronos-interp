"""
Deney 6: Probing – Chronos mean reversion hızını (rho) içeride temsil ediyor mu?

Davranış deneylerinde (exp1-3) model rho = 0.9 serilerini neredeyse random walk (rho = 1) gibi tahmin etti.
Soru: Model içeride rho = 0.9 ile rho = 1'i AYIRT EDEBİLİYOR MU? Edebiliyorsa bilgi var ama tahminde kullanılmıyor.

İki probe, encoder'ın her katmanında (token'lar üzerinde ortalama alınmış hidden state):
  A) Regresyon:   rho ~ U(0, 1) -> lineer probe (ridge) rho'yu ne kadar iyi tahmin ediyor? (R^2)
  B) Sınıflandırma: rho = 0.9 vs rho = 1.0 -> lineer probe (logistic) doğruluğu

Kontroller (Hewitt & Liang, 2019):
  - shuffled: Aynı probe, etiketler karıştırılmış. Probe ezberliyorsa burada da yüksek çıkar.
  - layer 0: Embedding katmanı (token'lar henüz birbirine bakmamış). Bağlamdan gelen bilginin alt sınırı.
  - random_weights = True: Aynı mimari ama eğitilmemiş model. Probe burada da başarılıysa,
    bilgi eğitimden değil mimariden / girdiden geliyor demektir.
  - veri tavanı (sadece B için): Ham veriden klasik AR(1) tahmini (rho_hat) ile aynı sınıflandırma.
    Bilgi veride ne kadar var, onu gösterir.

Seriler exp3'teki gibi standardize edilerek verilir (tokenizasyon etkisini dışarıda tutmak için).
Çalıştırma: PyCharm'da sağ tık -> Run.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONFIG = {
    "exp_name": "exp6_probe",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "context_length": 200,
    "n_regression": 600,      # rho ~ U(0, 1) olan seri sayısı
    "n_per_class": 300,       # rho = 0.9 ve rho = 1.0 için ayrı ayrı seri sayısı
    "batch_size": 100,
    "cv_folds": 5,
    "seed": 0,
    "random_weights": False,  # True: aynı mimari, rastgele ağırlıklar (kontrol). Öğrenilmiş bilgi yoksa probe çökmeli.
}


def make_ar1(rhos, length, mu, sigma, rng):
    n = len(rhos)
    x = np.empty((n, length))
    eps = rng.standard_normal((n, length))
    sd0 = np.where(rhos < 1, sigma / np.sqrt(np.clip(1 - rhos**2, 1e-12, None)), 0.0)
    x[:, 0] = mu + sd0 * eps[:, 0]
    for t in range(1, length):
        x[:, t] = mu + rhos * (x[:, t - 1] - mu) + sigma * eps[:, t]
    return x


def standardize(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)


@torch.no_grad()
def layer_features(pipe, series, batch_size):
    """Her encoder katmanı için token ortalaması alınmış hidden state: liste[(n, d_model)]."""
    encoder = pipe.model.model.encoder
    feats = None
    for i in range(0, len(series), batch_size):
        ctx = pipe._prepare_and_validate_context(context=torch.tensor(series[i:i + batch_size], dtype=torch.float32))
        ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
        out = encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
        m = mask.unsqueeze(-1).float()
        pooled = [((h * m).sum(1) / m.sum(1)).numpy() for h in out.hidden_states]   # 0 = embedding, 1..L = katmanlar
        if feats is None:
            feats = [[] for _ in pooled]
        for k, p in enumerate(pooled):
            feats[k].append(p)
    return [np.concatenate(f) for f in feats]


def ar1_estimate(x):
    """Klasik AR(1) katsayı tahmini (OLS): veri tavanı için."""
    xc = x - x.mean(1, keepdims=True)
    return (xc[:, 1:] * xc[:, :-1]).sum(1) / (xc[:, :-1] ** 2).sum(1)


def main():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    if cfg["random_weights"]:
        from transformers import T5ForConditionalGeneration
        pipe.model.model = T5ForConditionalGeneration(pipe.model.model.config).eval()
        cfg["exp_name"] += "_random_weights"
    L = cfg["context_length"]

    # ---------- A) regresyon: rho ~ U(0, 1) ----------
    rho_reg = rng.uniform(0, 1, cfg["n_regression"])
    X_reg = layer_features(pipe, standardize(make_ar1(rho_reg, L, cfg["mu"], cfg["sigma"], rng)), cfg["batch_size"])

    # ---------- B) sınıflandırma: rho = 0.9 vs 1.0 ----------
    n = cfg["n_per_class"]
    rho_cls = np.r_[np.full(n, 0.9), np.full(n, 1.0)]
    raw_cls = make_ar1(rho_cls, L, cfg["mu"], cfg["sigma"], rng)
    y_cls = (rho_cls == 1.0).astype(int)
    X_cls = layer_features(pipe, standardize(raw_cls), cfg["batch_size"])

    kf = KFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    shuffled_reg = rng.permutation(rho_reg)
    shuffled_cls = rng.permutation(y_cls)

    res = {"layers": [], "r2": [], "r2_std": [], "r2_shuffled": [],
           "acc": [], "acc_std": [], "acc_shuffled": []}
    print(f"== {cfg['exp_name']} | {cfg['model']} | katman sayısı: {len(X_reg) - 1} (+ embedding)")
    print(f"{'katman':<10}{'R2 (rho)':>12}{'R2 karışık':>13}{'doğruluk 0.9/1':>17}{'karışık':>10}")
    for k in range(len(X_reg)):
        r2 = cross_val_score(ridge(), X_reg[k], rho_reg, cv=kf, scoring="r2")
        r2s = cross_val_score(ridge(), X_reg[k], shuffled_reg, cv=kf, scoring="r2")
        acc = cross_val_score(logreg(), X_cls[k], y_cls, cv=skf, scoring="accuracy")
        accs = cross_val_score(logreg(), X_cls[k], shuffled_cls, cv=skf, scoring="accuracy")
        name = "embedding" if k == 0 else f"katman {k}"
        res["layers"].append(name)
        for key, v in [("r2", r2), ("r2_shuffled", r2s), ("acc", acc), ("acc_shuffled", accs)]:
            res[key].append(float(v.mean()))
        res["r2_std"].append(float(r2.std()))
        res["acc_std"].append(float(acc.std()))
        print(f"{name:<10}{r2.mean():>9.3f} ±{r2.std():.2f}{r2s.mean():>10.3f}"
              f"{acc.mean():>12.3f} ±{acc.std():.2f}{accs.mean():>10.3f}")

    # veri tavanı: ham veriden klasik AR(1) tahmini ile 0.9 vs 1 sınıflandırması
    rho_hat = ar1_estimate(raw_cls).reshape(-1, 1)
    ceiling = cross_val_score(logreg(), rho_hat, y_cls, cv=skf, scoring="accuracy")
    res["data_ceiling_acc"] = float(ceiling.mean())
    print(f"\nVeri tavanı (klasik AR(1) tahmini ile 0.9 vs 1 doğruluğu): {ceiling.mean():.3f} ±{ceiling.std():.2f}")
    print("Şans seviyesi: 0.500")

    # ---------- grafik ----------
    x = np.arange(len(res["layers"]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(x, res["r2"], yerr=res["r2_std"], marker="o", lw=2, capsize=3, label="probe (gerçek rho)")
    ax[0].plot(x, res["r2_shuffled"], "o--", color="0.5", label="kontrol: karışık etiket")
    ax[0].set_title("A) rho ~ U(0,1) lineer olarak okunabiliyor mu?", fontsize=10)
    ax[0].set_ylabel("çapraz doğrulama R²")
    ax[1].errorbar(x, res["acc"], yerr=res["acc_std"], marker="o", lw=2, capsize=3, label="probe (0.9 vs 1)")
    ax[1].plot(x, res["acc_shuffled"], "o--", color="0.5", label="kontrol: karışık etiket")
    ax[1].axhline(res["data_ceiling_acc"], color="k", ls=":", label="veri tavanı (klasik AR tahmini)")
    ax[1].axhline(0.5, color="0.7", lw=0.8)
    ax[1].set_title("B) rho = 0.9 ile random walk ayırt edilebiliyor mu?", fontsize=10)
    ax[1].set_ylabel("çapraz doğrulama doğruluğu")
    ax[1].set_ylim(0.4, 1.02)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(res["layers"], rotation=30, fontsize=8)
        a.legend(fontsize=7)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | standardize edilmiş AR(1) serileri", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": res}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
