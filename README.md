# fraud-anomaly-detection-streaming

Bu projeyi, gerçek zamanlı işlem verisinde dolandırıcılık ve anomali tespiti yapmak amacıyla geliştirdim. Amacım; akış (streaming) tabanlı bir simülasyon, basit veri üretimi ve iki farklı model yaklaşımı (autoencoder ve isolation forest) kullanarak anomali tespiti iş akışını göstermekti.

## Neden bu proje?

Gerçek dünya finansal verileri sürekli olarak akan ve değişen bir yapıya sahiptir. Batch tabanlı yaklaşımlar bazı senaryolarda yeterli olabilir, ancak anomali/dolandırıcılık tespiti için düşük gecikmeli, akış tabanlı çözümler daha uygundur. Bu projede:

- Akış verisi simülasyonu
- Basit veri üretimi araçları
- İki farklı model (autoencoder ve isolation forest)
- Basit scoring ve depolama altyapısı

gibi bileşenleri bir arada sundum ve deneysel bir prototip oluşturmayı hedefledim.

## Öne çıkan özellikler

- Gerçek zamanlı simülatör ile işlem akışını taklit etme (`src/streaming/simulator.py`).
- Otomatik olarak veri üreten yardımcı scriptler (`scripts/generate_data.py`, `src/data/generate_data.py`).
- Hem `autoencoder` hem de `isolation_forest` tabanlı modeller ile anomali tespiti örnekleri (`src/models/autoencoder.py`, `src/models/isolation_forest.py`).
- Basit veri depolama ve scoring arayüzleri (`src/fad_streaming/storage.py`, `src/fad_streaming/scoring.py`).
- PSI (Population Stability Index) ile dağılım sürüklenmesi analizi (`src/drift/psi.py`).

## Kurulum

Geliştirme ortamım Python 3.8+ üzerine kuruludur. Projeyi çalıştırmak için gerekli paketleri `requirements.txt` içinde belirttim.

1. Depoyu klonlayın:

```
git clone https://github.com/HumeyraErtas/fraud-anomaly-detection-streaming.git
cd fraud-anomaly-detection-streaming
```

2. Sanal ortam oluşturup bağımlılıkları yükleyin:

```
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

Not: Eğer `pip` paketleri sisteminizde uyumsuzsa, `requirements.txt`'i kontrol edip uyarlama yapabilirsiniz.

## Hızlı Başlangıç

- Veri üretmek için:

```
python scripts/generate_data.py
```

- Model eğitmek için (örnek autoencoder):

```
python scripts/train_autoencoder.py
```

- Stream simülasyonunu başlatmak için:

```
python scripts/run_streaming.py
```

- Hızlı görselleştirme / demo için `streamlit_app.py` dosyasını çalıştırabilirsiniz:

```
streamlit run streamlit_app.py
```

## Proje Yapısı (özet)

- `scripts/` : Prototip işlemleri çalıştırmak için yardımcı komut dosyaları (veri üretme, eğitim, streaming).
- `src/` : Projenin ana kaynak kodu.
	- `src/data/` : Veri üreticiler.
	- `src/models/` : Model tanımları (`autoencoder`, `isolation_forest`).
	- `src/streaming/` : Streaming simülatörü.
	- `src/fad_streaming/` : Konfigürasyon, özellik çıkarımı, scoring ve storage.
	- `src/drift/` : Drift/PSI ile ilgili yardımcı fonksiyonlar.
- `artifacts/` : Eğitilmiş modeller ve üretilen örnek çıktılar (gitignore olabilir).
- `data/` : Örnek/üretilmiş veri kümeleri.

## Nasıl çalışıyor? (kısa)

1. `scripts/generate_data.py` veya `src/data/generate_data.py` ile örnek işlem verisi oluşturuyorum.
2. `scripts/train_*.py` ile seçtiğim model türünü eğitiyorum.
3. `scripts/run_streaming.py` ile simülatörü çalıştırıyor, gelen örnekleri score edip depoluyorum.
4. `streamlit_app.py` üzerinden basit görselleştirme/izleme yapabiliyorum.

## Özelleştirme ve Deneyler

Projeyi kendi veri setinize göre kolayca uyarlayabilirsiniz:

- `src/fad_streaming/config.py` içindeki parametreleri güncelleyin.
- Yeni bir model denemek isterseniz `src/models/` altına yeni bir sınıf ekleyin ve `scripts/` içindeki eğitim/score akışını ona göre güncelleyin.

## Katkı

Bu repo prototip amaçlıdır. Hatalar veya geliştirme önerileri için issue açabilirsiniz. Daha kapsamlı katkılar (pull request) memnuniyetle karşılanır.

