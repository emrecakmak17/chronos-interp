# Deney günlüğü

Model: `amazon/chronos-t5-tiny` · context = 200 · horizon = 30 · her değer için 30 seri · 50 örnek yol · seed = 0
Not: Her değer için sadece 30 seri var; 0.1 civarındaki farklar gürültü olabilir. Belirsizlik aralıkları henüz hesaplanmadı.

---

## Deneme 1 – exp1_baseline – mean reversion, μ = 100
- **Hipotez:** Chronos AR(1) serilerinde ortalamaya dönüşü doğru tahmin eder (reversion slope ≈ ρ^h).
- **Değişen:** İlk çalıştırma.
- **Sonuç (reversion slope, h = 1 / 10 / 30):**
  | ρ | model | teori |
  |---|---|---|
  | 0.0 | 0.02 / −0.10 / −0.09 | 0 / 0 / 0 |
  | 0.5 | 0.46 / 0.01 / 0.20 | 0.50 / 0 / 0 |
  | 0.9 | 0.98 / 0.71 / 0.80 | 0.90 / 0.35 / 0.04 |
  | 1.0 | 1.01 / 1.04 / 1.05 | 1 / 1 / 1 |
- **Yorum:** Hızlı dönüş (ρ ≤ 0.5) ve random walk doğru. **Yavaş dönüşte (ρ = 0.9) model seriyi neredeyse random walk gibi tahmin ediyor.**
- **Sonraki adım:** Chronos makalesi (Bölüm 5.7) seviye büyük, varyans küçükken token hassasiyetinin düştüğünü söylüyor. μ = 100, σ = 1'de bin genişliği ≈ 0.73. Hipotez: sorun tokenizasyon.

## Deneme 2 – exp2_mu10 – seviye 100 → 10
- **Hipotez:** Hassasiyet 10 kat artarsa ρ = 0.9 tahmini teoriye yaklaşır.
- **Değişen:** μ = 10.
- **Sonuç (ρ = 0.9):** 0.93 / 0.58 / 0.52 (teori 0.90 / 0.35 / 0.04), ortalama mutlak hata 0.341.
- **Yorum:** Biraz iyileşti ama hâlâ teoriden çok uzak. Tokenizasyon tek sebep gibi görünmüyor.
- **Sonraki adım:** Hassasiyet sorununu tamamen ortadan kaldır (standardizasyon).

## Deneme 3 – exp3_standardize – seri modele verilmeden önce standardize edildi
- **Hipotez:** Sorun tokenizasyonsa, standardizasyon ρ = 0.9'u düzeltir (Chronos yazarlarının önerdiği çözüm).
- **Değişen:** preprocess = standardize (μ = 100).
- **Sonuç:**
  | ρ | model | teori | ort. mutlak hata |
  |---|---|---|---|
  | 0.0 | −0.00 / −0.00 / −0.01 | 0 / 0 / 0 | 0.012 |
  | 0.5 | 0.50 / 0.09 / 0.05 | 0.50 / 0 / 0 | 0.075 |
  | 0.9 | 0.96 / 0.70 / 0.62 | 0.90 / 0.35 / 0.04 | 0.407 |
  | 1.0 | 1.00 / 0.97 / 0.91 | 1 / 1 / 1 | 0.046 |
- **Yorum:** ρ = 0 ve 0.5 en iyi hâline geldi, ama **ρ = 0.9 düzelmedi.** Hipotez reddedildi: **sorun tokenizasyonda değil, modelin kendisinde.** Ayrıca random walk'u (ρ = 1) uzun vadede hafifçe ortalamaya dönüyormuş gibi tahmin ediyor: model ρ = 0.9 ile 1'i iki yönden birbirine yaklaştırıyor.
- **Sonraki adım:** Model içeride ρ = 0.9 ile 1'i ayırt edebiliyor mu? (Probe.) Ediyorsa, bilgi var ama kullanılmıyor mu? (Amnesic probing / steering.)

## Deneme 4 – exp4_volatility – farklı σ'lı random walk'lar
- **Hipotez:** %10–%90 tahmin aralığı teorideki gibi σ√h ile genişler (oran ≈ 1).
- **Değişen:** Kavram = volatility, σ = 0.5, 1, 2, 4 (μ = 100, standardizasyon yok).
- **Sonuç (aralık genişliği / teorik genişlik, h = 1 / 10 / 30):**
  | σ | model | ort. mutlak hata |
  |---|---|---|
  | 0.5 | 1.04 / 1.09 / 1.16 | 0.099 |
  | 1.0 | 0.89 / 0.97 / 1.07 | 0.030 |
  | 2.0 | 0.86 / 0.80 / 0.81 | 0.176 |
  | 4.0 | 0.89 / 0.72 / 0.66 | 0.280 |
- **Yorum:** σ = 1'de neredeyse kusursuz. **Oynaklık arttıkça aralıklar fazla dar:** σ = 4'te 30 adım sonra gerçek riskin sadece ~%66'sını gösteriyor. Düşük oynaklıkta ise biraz fazla geniş. Model tahmin ettiği oynaklığı "orta bir değere" doğru çekiyor gibi. **Güvenilirlik açısından kritik: model riski tam da riskin yüksek olduğu durumda küçümsüyor.** (σ = 0.5'teki fazla genişlik kısmen tokenizasyondan olabilir: bin genişliği ≈ 0.73 > σ.)
- **Sonraki adım:** Standardizasyonla tekrar et (tokenizasyon etkisini ayır); volatility probe'u.

## Deneme 5 – exp5_trend – drift'li random walk
- **Hipotez:** Model tahmininde adım başına eğim ≈ drift.
- **Değişen:** Kavram = trend, drift = 0, 0.05, 0.1, 0.2.
- **Sonuç (adım başına eğim, h = 1 / 10 / 30):**
  | drift | model | ort. mutlak hata |
  |---|---|---|
  | 0 | 0.03 / 0.05 / 0.04 | 0.049 |
  | 0.05 | 0.03 / 0.05 / 0.05 | 0.007 |
  | 0.1 | 0.11 / 0.10 / 0.07 | 0.018 |
  | 0.2 | 0.19 / 0.14 / 0.12 | 0.068 |
- **Yorum:** Kısa vadede trend doğru. **Güçlü trendi uzun vadede küçümsüyor** (drift = 0.2'de 30 adımda ~%60'ı); Chronos makalesindeki gözlemle uyumlu. **Trend yokken küçük bir yukarı trend uyduruyor** (≈ 0.04): olası "desen halüsinasyonu", ama 30 seriyle gürültü de olabilir.
- **Sonraki adım:** Seri sayısını artır, birden fazla seed ile belirsizlik aralığı ver.

## Deneme 6 – exp6_probe – probing: model ρ'yu içeride biliyor mu?
- **Soru:** Davranışta ρ = 0.9 ile random walk'u ayıramayan model, içeride ayırt edebiliyor mu?
- **Yöntem:** Standardize edilmiş AR(1) serileri. Encoder'ın her katmanında token ortalaması alınmış hidden state üzerine lineer probe, 5-katlı çapraz doğrulama.
  - A) ρ ~ U(0, 1), 600 seri → ridge regresyon (R²)
  - B) ρ = 0.9 vs 1.0, 2 × 300 seri → logistic regresyon (doğruluk)
- **Kontroller:** karışık etiket (Hewitt & Liang), embedding katmanı, rastgele ağırlıklı aynı mimari, veri tavanı (ham veriden klasik AR(1) tahmini).
- **Sonuç:**
  | | R² (ρ) | Doğruluk 0.9 / 1 |
  |---|---|---|
  | Embedding | 0.00 | 0.55 |
  | Katman 1 | 0.90 ± 0.02 | 0.957 ± 0.02 |
  | Katman 2 | 0.92 ± 0.01 | 0.957 ± 0.02 |
  | Katman 3 | 0.93 ± 0.01 | 0.955 ± 0.02 |
  | Katman 4 | 0.94 ± 0.00 | 0.957 ± 0.02 |
  | Karışık etiket (tüm katmanlar) | ≈ −0.02 | ≈ 0.46–0.50 |
  | Rastgele ağırlıklı model (tüm katmanlar) | ≈ −0.01 | ≈ 0.54 |
  | Veri tavanı (klasik AR(1)) | – | 0.955 ± 0.02 |
  | Şans | – | 0.50 |
- **Yorum:** Eğitilmiş Chronos'un encoder'ı ρ = 0.9 ile random walk'u **klasik istatistiksel tahmin kadar iyi** (veri tavanında) ayırt ediyor, bunu **ilk katmanda** yapıyor. Kontrollerin hepsi şans seviyesinde: bilgi probe'un ezberinden ya da mimariden değil, **eğitimden** geliyor. Buna karşın davranışta (Deneme 3) model ρ = 0.9'u neredeyse random walk gibi tahmin ediyor.
  **→ Chronos yavaş mean reversion'ı içeride biliyor ama tahminde kullanmıyor (okunabilir ≠ kullanılır).**
- **Sınırlama:** Probe yalnızca encoder'a bakıyor. Tahmini decoder üretiyor; bilgi decoder'a aktarılırken kayboluyor ya da decoder onu görmezden geliyor olabilir.
- **Sonraki adım (Sunum II):** Causal test. (a) Encoder çıktısında ρ yönüne steering (Wiliński vd.) ve amnesic silme (INLP, Elazar vd.); kontrol: rastgele yön. (b) Decoder'da ρ okunabiliyor mu? Bilginin nerede kaybolduğunu bulmak.

---

## Genel özet (Sunum I için)
- Chronos Tiny **hızlı mean reversion'ı, orta oynaklığı ve zayıf trendi** doğru tahmin ediyor.
- Üç sistematik hata: (1) **yavaş mean reversion'ı random walk sanıyor**, (2) **yüksek oynaklıkta riski küçümsüyor**, (3) **güçlü trendi uzun vadede küçümsüyor.**
- Deneme 1–3 zinciri gösterdi ki (1) tokenizasyon kaynaklı değil.
- **Deneme 6 (probe):** Model ρ = 0.9 ile random walk'u içeride veri tavanında (%95.7) ayırt ediyor; kontroller şans seviyesinde. **Bilgi encoder'da var, tahmine yansımıyor.**
- Sıradaki soru (causal): Bu bilgi tahmine neden yansımıyor, nerede kayboluyor, ve müdahale ile kullanılır hâle getirilebilir mi?
