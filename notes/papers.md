# Makale notları

## 1. Chronos: Learning the Language of Time Series (Ansari vd., 2024) – arXiv:2403.07815
- **Fikir:** Zaman serisini token'a çevirip T5 dil modelini "sonraki token" görevine eğitmek.
- **Tokenization:** Önce mean scaling (seri, geçmiş değerlerin ortalama mutlak değeri s'ye bölünür), sonra [−15, +15] aralığı 4094 eşit bin'e bölünür (quantization).
- **Eğitim verisi:** Gerçek veriye ek olarak TSMixup (serileri karıştırma) ve KernelSynth (Gaussian process ile sentetik seri).
- **Sonuç:** 42 veri setinde zero-shot performansı, o veriye özel eğitilmiş modellerle başa baş.
- **Bölüm 5.7 (Limitations), bizim için kritik:**
  - AR(1)'de makul tahmin ama gerçek AR modelinden kötü (Şekil 14).
  - Kısa context'te trendi küçümsüyor (Şekil 13).
  - **Loss of precision (Şekil 16b):** Bin genişliği orijinal birimde 30s/(B−1). Seviye varyansa göre büyükse hassasiyet kaybolur.
- **Projeye bağlantı:** μ = 100, σ = 1 ile bin genişliği ≈ 0.73 → her adımdaki hareket sadece 1-2 bin. Deneme 1'de ρ = 0.9'un random walk gibi tahmin edilmesinin olası sebebi. Deneme 2 (μ = 10) ve Deneme 3 (standardizasyon, yazarların önerisi) bunu test eder.

## 2. On the Internal Semantics of Time-Series Foundation Models (Pandey vd., 2025) – arXiv:2511.15324
- **Tür:** NeurIPS 2025 workshop makalesi, 4 sayfa.
- **Soru:** Chronos ve MOMENT; AR(1), level shift, random walk (drift), spectral, time warped, trend ve variance shift kavramlarını içeride nasıl temsil ediyor?
- **Yöntem:** Sadece probing. Katman başına pooled hidden state → lineer probe → parametre tahmini (MSE). Ek olarak CKA ve UMAP/PCA/t-SNE.
- **Bulgular:**
  - AR(1), trend, level shift erken katmanlarda (≈ 2. katman) lineer olarak okunabiliyor.
  - Variance shift gibi kavramlar derin katmanlarda daha iyi okunuyor.
  - Spectral ve time warping en zor.
  - Chronos, MOMENT'ten daha düzenli temsiller üretiyor.
  - Kavram embedding'leri yaklaşık toplanabilir: emb(A) + emb(B) ≈ emb(A+B).
- **Boşluk:** Bilginin tahminde kullanılıp kullanılmadığını test etmiyorlar; future work'te "causal probes" öneriyorlar. **Bizim projenin çıkış noktası.**
- **Farklar:** AR(1)'i 0 etrafında üretip z-score ile normalize ediyorlar (biz 100 seviyesinde). Chronos boyutu açıkça belirtilmemiş.

## 3. Amnesic Probing (Elazar vd., 2021) – arXiv:2006.00995
- **Soru:** Probe bir bilgiyi buluyorsa, model o bilgiyi kullanıyor mu?
- **Yöntem:** Bilgiyi temsilden sil, ana görevdeki performansa bak. Silme: INLP (Iterative Nullspace Projection) – probe'un yönünü tekrar tekrar temsilden çıkarmak.
- **Kontrol:** Rand – aynı sayıda rastgele yönü silmek. Düşüş Rand'dan büyükse bilgi gerçekten kullanılıyor.
- **Bulgular (BERT):**
  - Probe doğruluğu ile görev için önem arasında korelasyon yok (Spearman 0.085, p = 0.87).
  - Bazı bilgiler silinince model çok bozuluyor; bazıları silinince hiç bozulmuyor, hatta biraz iyileşiyor.
- **Projeye bağlantı:** Chronos'ta ρ yönünü probe ile bul, INLP ile sil, reversion slope 1'e mi çıkıyor (random walk gibi tahmin) bak. Kontrol: rastgele yön silme. **Ana causal test adayı.**

## 4. Towards Best Practices of Activation Patching (Zhang & Nanda, 2024) – arXiv:2309.16042
- **Activation patching:** Clean girdiyle çalıştır ve aktivasyonları kaydet → corrupted girdiyle çalıştır → corrupted çalıştırmada tek bir bileşeni clean aktivasyonla değiştir; çıktı clean'e dönüyorsa bileşen önemli.
- **Bulgular:**
  - Corruption yöntemi sonucu değiştiriyor. GN (Gaussian noise) modeli dağılım dışına çıkarıp yanıltıcı sonuç verebiliyor; **STR (gerçekçi, benzer girdiyle değiştirme) öneriliyor.**
  - Metrik olarak olasılık yerine **logit difference** öneriliyor (negatif etkili bileşenleri de gösteriyor).
  - Kayan pencere patching tek katmana göre daha belirgin sonuç veriyor, ama yorumu farklı.
- **Projeye bağlantı:** Clean = ρ = 0.5 serisi, corrupted = aynı seviye ve σ'da ρ = 0.95 serisi (STR'nin zaman serisi karşılığı, gürültü ekleme değil). Metrik: reversion slope.

## Sunumdaki hikâye
Chronos fiyat serilerini token'a çevirip tahmin ediyor, ama tokenizasyonun hassasiyet kaybı var (Deneme 1-2). Internal Semantics, mean reversion / trend / oynaklık bilgisinin içeride **okunabildiğini** gösterdi ama kullanıldığını test etmedi. Amnesic Probing "okunabilir ≠ kullanılır" olduğunu gösterip silme yöntemini verdi; patching makalesi causal testin doğru yapılışını anlattı. Ben bu yöntemleri Chronos'a uygulayıp bu bilgilerin tahminde gerçekten kullanılıp kullanılmadığını test ediyorum.
