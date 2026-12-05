# Chronos mean reversion'ı (ortalamaya dönüş) gerçekten kullanıyor mu? Bir mechanistic interpretability çalışması

MYZ 310E – Fizikte Makine Öğrenmesi, Güz 2026 · Muhammed Emre Çakmak

## Araştırma sorusu
Amazon'un Chronos'u gibi zaman serisi foundation model'leri finans gibi yüksek riskli alanlarda tahmin için kullanılıyor.
Önceki çalışmalar (*On the Internal Semantics of TSFMs*, 2025), AR(1) mean reversion (ortalamaya dönüş) ve random walk (rastgele yürüyüş) gibi kavramların
Chronos'un hidden state'lerinden **lineer olarak okunabildiğini** (probe) gösterdi. Ama okunabilen bilgi, **kullanılan** bilgi değildir.

**Soru:** Chronos, tahmin yaparken mean reversion (ortalamaya dönüş) hızının (ρ) iç temsilini nedensel olarak (causally) kullanıyor mu?

## Plan
1. **Davranış (baseline):** Chronos AR(1) serilerini doğru tahmin ediyor mu? Modelin reversion slope'u (geri dönüş eğimi) teorik ρ^h ile karşılaştırılır.
2. **Probing:** ρ, encoder activation'larından okunabiliyor mu? Kontrol: karıştırılmış etiketler (control task).
3. **Causal test:** Activation patching. Seriler arasında ρ temsilini değiştirip tahminin buna göre değişip değişmediğine bakılır.

## Çalıştırma
1. `requirements.txt` içindeki paketleri kur (PyCharm: *Settings → Project → Python Interpreter*, ya da terminalde `pip install -r requirements.txt`).
2. `run_experiment.py` dosyasını çalıştır.

Her denemede `run_experiment.py` dosyasının başındaki `CONFIG`'i değiştir. Grafikler `results/figures/`, sayılar `results/` klasörüne kaydedilir.

## Kayıtlar
Her deneme [`notes/experiment_log.md`](notes/experiment_log.md) dosyasına, makale notları [`notes/papers.md`](notes/papers.md) dosyasına yazılır.
