"""
Deney 12: Head ablation – encoder'daki hangi attention head ortalamaya dönüşü ve oynaklığı işliyor?

Şimdiye kadar representation düzeyindeydik ("bilgi encoder çıktısında var mı, kullanılıyor mu?").
Burada bir adım daha mekanik soruyoruz: bu davranışı HANGİ BİLEŞEN üretiyor?

Yöntem: Encoder'daki her attention head'i tek tek kapat, davranış ne kadar değişiyor ölç.
  - Head'in çıktısı, T5'te çıkış projeksiyonuna (SelfAttention.o) giren vektörün ilgili dilimi.
    Bu dilime forward_pre_hook ile müdahale ediyoruz.
  - mean ablation (ana yöntem): head'in çıktısını, referans serilerdeki ortalama değeriyle değiştir.
    Modeli alışık olmadığı bir duruma sokmaz.
  - zero ablation (kontrol): head'in çıktısını sıfırla (Bao vd., Universal Redundancies).

İki davranış ölçülür:
  A) Ortalamaya dönüş: standardize AR(1), ρ = 0.9, reversion slope h = 10 (teori 0.35)
  B) Oynaklık: seviye 100 random walk, aralık genişliği σ = 4 / σ = 1, h = 10 (teori 4)

Gürültü seviyesi: müdahalesiz ölçümün seed'ler arası farkı. Bir head'in etkisi bundan çok büyük olmalı.
Fonksiyonlar causal.py ve steer_volatility.py'den alınır (aynı klasörde olmalılar).
Çalıştırma: sağ tık -> Run. Süre: yaklaşık 45–60 dakika.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from causal import make_ar1, reversion_slope, standardize
from steer_volatility import interval_width, random_walk

CONFIG = {
    "exp_name": "exp12_head_ablation",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "context_length": 200,
    "horizon": 10,
    "num_samples": 50,
    "n_test": 100,
    "n_reference": 200,          # mean ablation için ortalama hesaplanan seri sayısı
    "batch_size": 100,
    "predict_batch": 20,
    "ablations": ["mean", "zero"],
    "seeds": [0, 1, 2],
}


class HeadAblator:
    """Encoder self-attention'ın çıkış projeksiyonuna giden vektörde tek bir head'in dilimini değiştirir."""

    def __init__(self, encoder):
        self.blocks = [blk.layer[0].SelfAttention for blk in encoder.block]
        self.n_layers = len(self.blocks)
        self.n_heads = self.blocks[0].n_heads
        self.d_kv = self.blocks[0].key_value_proj_dim
        self.target = None        # (layer, head, mode)
        self.means = None         # [layer][head] -> tensor(d_kv)
        self.capture = None
        for li, att in enumerate(self.blocks):
            att.o.register_forward_pre_hook(self._make_hook(li))

    def _make_hook(self, li):
        def hook(module, args):
            x = args[0]
            if self.capture is not None:
                self.capture[li].append(x.detach().reshape(-1, self.n_heads, self.d_kv).mean(0))
            if self.target is None or self.target[0] != li:
                return None
            _, h, mode = self.target
            x = x.clone()
            sl = slice(h * self.d_kv, (h + 1) * self.d_kv)
            x[..., sl] = 0.0 if mode == "zero" else self.means[li][h]
            return (x,)
        return hook

    @torch.no_grad()
    def compute_means(self, pipe, series, batch_size):
        self.capture = [[] for _ in range(self.n_layers)]
        for i in range(0, len(series), batch_size):
            ctx = pipe._prepare_and_validate_context(context=torch.tensor(series[i:i + batch_size], dtype=torch.float32))
            ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
            pipe.model.model.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
        means = [torch.stack(c).mean(0) for c in self.capture]   # [layer] -> (heads, d_kv)
        self.capture = None
        return means


def measure(pipe, data, cfg, seed):
    """İki davranış: ρ = 0.9 reversion slope (h = 10) ve aralık ölçeklemesi σ4/σ1 (h = 10)."""
    c = dict(cfg, seed=seed)
    slope = reversion_slope(pipe, data["ar09"], c)[-1]
    w1 = interval_width(pipe, data["rw1"], c, seed)[-1]
    w4 = interval_width(pipe, data["rw4"], c, seed)[-1]
    return float(slope), float(w4 / w1)


def main():
    cfg = CONFIG
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    abl = HeadAblator(pipe.model.model.encoder)
    L, H = abl.n_layers, abl.n_heads
    print(f"== {cfg['exp_name']} | {cfg['model']} | encoder: {L} katman × {H} head = {L * H} head")

    # mean ablation için ortalamalar: her görevin kendi veri dağılımından
    rng = np.random.default_rng(123)
    n_ref, Lc = cfg["n_reference"], cfg["context_length"]
    ref_ar = standardize(make_ar1(rng.uniform(0, 1, n_ref), Lc, cfg["mu"], cfg["sigma"], rng))[0]
    ref_rw = random_walk(np.exp(rng.uniform(np.log(0.25), np.log(4.0), n_ref)), Lc, cfg["mu"], rng)
    means_ar = abl.compute_means(pipe, ref_ar, cfg["batch_size"])
    means_rw = abl.compute_means(pipe, ref_rw, cfg["batch_size"])

    results = {"baseline": [], "mean": [], "zero": []}
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        n = cfg["n_test"]
        data = {"ar09": make_ar1(np.full(n, 0.9), Lc, cfg["mu"], cfg["sigma"], rng),
                "rw1": random_walk(np.full(n, 1.0), Lc, cfg["mu"], rng),
                "rw4": random_walk(np.full(n, 4.0), Lc, cfg["mu"], rng)}
        abl.target = None
        base = measure(pipe, data, cfg, seed)
        results["baseline"].append(base)
        print(f"\nseed {seed} | müdahalesiz: slope {base[0]:.3f}, ölçekleme {base[1]:.2f}", flush=True)
        for mode in cfg["ablations"]:
            grid = np.zeros((L, H, 2))
            for li in range(L):
                for h in range(H):
                    # her görev kendi ortalamasıyla: önce AR ortalaması (slope), sonra RW ortalaması (ölçekleme)
                    abl.means = means_ar
                    abl.target = (li, h, mode)
                    c = dict(cfg, seed=seed)
                    slope = float(reversion_slope(pipe, data["ar09"], c)[-1])
                    abl.means = means_rw
                    w1 = interval_width(pipe, data["rw1"], c, seed)[-1]
                    w4 = interval_width(pipe, data["rw4"], c, seed)[-1]
                    abl.target = None
                    grid[li, h] = (slope, float(w4 / w1))
                print(f"   {mode} ablation, katman {li} bitti", flush=True)
            results[mode].append(grid.tolist())

    base = np.array(results["baseline"])                 # (seeds, 2)
    noise = base.std(0) if len(base) > 1 else np.zeros(2)
    print(f"\n== Sonuç ({len(cfg['seeds'])} seed ortalaması)")
    print(f"Müdahalesiz: slope {base[:, 0].mean():.3f} (teori 0.35), ölçekleme {base[:, 1].mean():.2f} (teori 4)")
    print(f"Gürültü (seed'ler arası std): slope ±{noise[0]:.3f}, ölçekleme ±{noise[1]:.2f}")

    fig, ax = plt.subplots(len(cfg["ablations"]), 2, figsize=(10, 4.2 * len(cfg["ablations"])), squeeze=False)
    names = ["Δ reversion slope (ρ = 0.9, h = 10)\n+ : ortalamaya daha YAVAŞ dönüyor",
             "Δ aralık ölçeklemesi σ4/σ1 (h = 10)\n− : oynaklığa daha AZ tepki"]
    for r, mode in enumerate(cfg["ablations"]):
        per_seed = np.array(results[mode]) - base[:, None, None, :]   # (seeds, L, H, 2): eşleştirilmiş fark
        delta = per_seed.mean(0)
        dstd = per_seed.std(0)
        print(f"\n{mode} ablation – Δ (ablasyonlu − müdahalesiz)")
        for k, label in enumerate(["slope", "ölçekleme"]):
            print(f"  {label}:")
            print("          " + "".join(f"head {h:<12}" for h in range(H)))
            for li in range(L):
                print(f"  katman {li} " + "".join(f"{delta[li, h, k]:+8.3f} ±{dstd[li, h, k]:.2f}" for h in range(H)))
            li, h = np.unravel_index(np.abs(delta[:, :, k]).argmax(), (L, H))
            print(f"  en büyük etki: katman {li}, head {h}: {delta[li, h, k]:+.3f} ±{dstd[li, h, k]:.3f}")
            same_sign = np.all(np.sign(per_seed[:, :, :, k]) == np.sign(delta[None, :, :, k]), axis=0)
            reliable = same_sign & (np.abs(delta[:, :, k]) > 2 * dstd[:, :, k]) & (np.abs(delta[:, :, k]) > noise[k])
            hits = [f"katman {a}, head {b} ({delta[a, b, k]:+.3f})" for a, b in zip(*np.where(reliable))]
            print("  güvenilir (her seed aynı yön, |Δ| > 2 std ve > gürültü): " + (", ".join(hits) if hits else "yok"))
        for k in range(2):
            a = ax[r, k]
            lim = max(np.abs(delta[:, :, k]).max(), 1e-6)
            im = a.imshow(delta[:, :, k], cmap="RdBu_r", vmin=-lim, vmax=lim)
            for li in range(L):
                for h in range(H):
                    a.text(h, li, f"{delta[li, h, k]:+.2f}", ha="center", va="center", fontsize=8,
                           color="white" if abs(delta[li, h, k]) > 0.6 * lim else "black")
            a.set_xticks(range(H)); a.set_yticks(range(L))
            a.set_xlabel("head"); a.set_ylabel("encoder katmanı")
            a.set_title(f"{mode} ablation · {names[k]}", fontsize=9)
            fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | gürültü: slope ±{noise[0]:.3f}, ölçekleme ±{noise[1]:.2f}", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": results, "noise": noise.tolist()}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
