"""
Deney 13: Attention pattern – katman 0, head 2 neye bakıyor?

Deneme 12: katman 0 head 2 kapatılınca model ortalamaya daha hızlı dönüyor ve oynaklığa daha güçlü
tepki veriyor. Bu head tahmini random walk'a ve dar aralığa çekiyor gibi. Peki NEYE bakıyor?

Encoder'ın attention ağırlıklarını okuyoruz (müdahale yok). Her head için dört ölçü:
  1. Son değerlere odak: tüm sorgu token'larının attention'ının yüzde kaçı serinin son 5 değerine gidiyor?
     (Random walk'ta en iyi tahmin = son değer. Bu head son değere bakıyorsa "kopyala" davranışını açıklar.)
  2. Yerellik: attention ağırlıklı ortalama uzaklık |i - j| (küçük = yakın komşulara bakıyor).
  3. Aynı değere odak: sorgu ile aynı kutuya (± 2 bin) düşen token'lara giden attention payı,
     rastgele beklentiye oranı (> 1: "aynı değeri bul" davranışı).
  4. Entropi: düşük = keskin (az token'a bakıyor), yüksek = dağınık (Bao vd.: keskin head'ler kopyalama yapar).
Ayrıca katman 0 head'leri için göreli konuma göre ortalama attention eğrisi ve k0h2'nin attention matrisi çizilir.

Veri: Deneme 12'deki gibi standardize AR(1), ρ = 0.9 (ve karşılaştırma için random walk).
Çalıştırma: sağ tık -> Run. Süre: 1–3 dakika.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from causal import make_ar1, standardize

CONFIG = {
    "exp_name": "exp13_attn_pattern",
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "context_length": 200,
    "n_series": 100,
    "last_k": 5,          # "son değerler" penceresi
    "same_bin": 2,        # aynı değer sayılan kutu farkı
    "max_offset": 30,     # göreli konum eğrisinde gösterilen aralık
    "focus": [0, 2],      # incelenen head (katman, head)
    "seed": 0,
}


@torch.no_grad()
def get_attentions(pipe, series):
    ctx = pipe._prepare_and_validate_context(context=torch.tensor(series, dtype=torch.float32))
    ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
    out = pipe.model.model.encoder(input_ids=ids, attention_mask=mask, output_attentions=True, return_dict=True)
    att = torch.stack(out.attentions, 1).numpy()      # (B, L, H, T, T)
    return att, ids.numpy(), mask.numpy()


def head_metrics(att, ids, mask, cfg):
    """att: (B, L, H, T, T). Son token EOS olabilir; 'veri' token'ları maskede 1 olan ve EOS olmayanlar."""
    B, L, H, T, _ = att.shape
    eos = pipe_eos(ids)
    data = (mask == 1) & (ids != eos)                 # (B, T)
    pos = np.arange(T)
    res = {k: np.zeros((L, H)) for k in ["last", "dist", "same_ratio", "entropy"]}
    for b in range(B):
        d_idx = np.where(data[b])[0]
        last_set = d_idx[-cfg["last_k"]:]
        a = att[b][:, :, d_idx]                       # sorgular: veri token'ları -> (L, H, n, T)
        # 1. son değerlere giden pay
        res["last"] += a[..., last_set].sum(-1).mean(-1)
        # 2. ağırlıklı uzaklık
        dist = np.abs(d_idx[:, None] - pos[None, :])  # (n, T)
        res["dist"] += (a * dist).sum(-1).mean(-1)
        # 3. aynı değere (± same_bin) giden pay / rastgele beklenti
        tok = ids[b]
        same = (np.abs(tok[d_idx][:, None] - tok[None, :]) <= cfg["same_bin"]) & data[b][None, :]
        same[np.arange(len(d_idx)), d_idx] = False     # sorgunun kendisi sayılmaz
        frac = (a * same).sum(-1).mean(-1)
        base = same.sum(-1).mean() / data[b].sum()
        res["same_ratio"] += frac / max(base, 1e-9)
        # 4. entropi
        res["entropy"] += (-(a * np.log(a + 1e-12)).sum(-1)).mean(-1)
    return {k: v / B for k, v in res.items()}


_EOS = {"id": None}
def pipe_eos(ids):
    return _EOS["id"]


def offset_curve(att, ids, mask, layer, max_off):
    """Göreli konum (anahtar - sorgu) başına ortalama attention, katman 'layer' head'leri için."""
    B, L, H, T, _ = att.shape
    eos = pipe_eos(ids)
    offs = np.arange(-max_off, max_off + 1)
    curve = np.zeros((H, len(offs)))
    cnt = np.zeros(len(offs))
    for b in range(B):
        d_idx = np.where((mask[b] == 1) & (ids[b] != eos))[0]
        for qi in d_idx:
            for k, o in enumerate(offs):
                kj = qi + o
                if 0 <= kj < T:
                    curve[:, k] += att[b, layer, :, qi, kj]
                    cnt[k] += 1
    return offs, curve / np.maximum(cnt, 1)


def main():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    _EOS["id"] = pipe.tokenizer.config.eos_token_id
    # attention ağırlıklarını alabilmek için "eager" attention (sdpa ağırlık döndürmüyor; sonuç aynı)
    m = pipe.model.model
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    else:
        m.config._attn_implementation = "eager"
    fl, fh = cfg["focus"]
    n, Lc = cfg["n_series"], cfg["context_length"]
    sets = {
        "AR(1) ρ = 0.9": standardize(make_ar1(np.full(n, 0.9), Lc, cfg["mu"], cfg["sigma"], rng))[0],
        "random walk": standardize(make_ar1(np.full(n, 1.0), Lc, cfg["mu"], cfg["sigma"], rng))[0],
    }
    results = {}
    for name, series in sets.items():
        att, ids, mask = get_attentions(pipe, series)
        L, H = att.shape[1], att.shape[2]
        m = head_metrics(att, ids, mask, cfg)
        results[name] = {k: v.tolist() for k, v in m.items()}
        print(f"\n== {name} | {L} katman × {H} head")
        print(f"{'head':<10}{'son 5 değere':>14}{'ort. uzaklık':>14}{'aynı değer (×)':>16}{'entropi':>10}")
        for l in range(L):
            for h in range(H):
                tag = "  <-- k0h2" if (l, h) == (fl, fh) else ""
                print(f"k{l}h{h:<7}{m['last'][l, h]:>13.1%}{m['dist'][l, h]:>14.1f}{m['same_ratio'][l, h]:>16.2f}"
                      f"{m['entropy'][l, h]:>10.2f}{tag}")
        n_data = int(((mask == 1) & (ids != _EOS["id"])).sum(1).mean())
        print(f"(Karşılaştırma: düzgün dağılımda son 5 değere pay = {cfg['last_k'] / n_data:.1%}, "
              f"ortalama uzaklık ≈ {n_data / 3:.0f}, entropi = {np.log(n_data):.2f})")
        if name.startswith("AR"):
            att_ar, ids_ar, mask_ar = att, ids, mask

    offs, curve = offset_curve(att_ar, ids_ar, mask_ar, fl, cfg["max_offset"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for h in range(curve.shape[0]):
        ax[0].plot(offs, curve[h], lw=3 if h == fh else 1.2, label=f"k{fl}h{h}" + (" (odak)" if h == fh else ""))
    ax[0].set_xlabel("göreli konum (anahtar − sorgu)")
    ax[0].set_ylabel("ortalama attention")
    ax[0].set_title(f"Katman {fl} head'leri: hangi uzaklığa bakıyor?", fontsize=10)
    ax[0].legend(fontsize=8)
    A = att_ar[:, fl, fh].mean(0)
    im = ax[1].imshow(A, cmap="viridis", aspect="auto")
    ax[1].set_title(f"k{fl}h{fh} ortalama attention matrisi (AR(1) ρ = 0.9)", fontsize=10)
    ax[1].set_xlabel("anahtar (key) konumu")
    ax[1].set_ylabel("sorgu (query) konumu")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    m = np.array(results["AR(1) ρ = 0.9"]["last"])
    Lh = m.size
    labels = [f"k{l}h{h}" for l in range(m.shape[0]) for h in range(m.shape[1])]
    colors = ["C3" if (l, h) == (fl, fh) else "0.6" for l in range(m.shape[0]) for h in range(m.shape[1])]
    ax[2].bar(range(Lh), m.ravel() * 100, color=colors)
    ax[2].axhline(cfg["last_k"] / n_data * 100, color="k", ls=":", lw=1, label="düzgün dağılım")
    ax[2].set_xticks(range(Lh))
    ax[2].set_xticklabels(labels, rotation=90, fontsize=7)
    ax[2].set_ylabel("son 5 değere giden attention (%)")
    ax[2].set_title("Tüm head'ler: son değerlere odak", fontsize=10)
    ax[2].legend(fontsize=8)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']}", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
