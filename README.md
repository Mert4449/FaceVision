# 🎥 FaceVision

**Python ile geliştirilmiş, masaüstü arayüzlü gerçek zamanlı yüz tanıma uygulaması.**

Kameradan gelen görüntüde yüzleri algılar, daha önce kaydedilmiş kişilerle eşleştirir ve tanımadığı yüzleri tek tıkla isimle kaydetmeye izin verir. Veriler yerel bir SQLite veritabanında saklanır.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

> 📸 _Ekran görüntüsü eklenecek:_ uygulamanın bir görüntüsünü `docs/screenshot.png` olarak ekleyip bu satırı `![FaceVision](docs/screenshot.png)` ile değiştirin.

---

## 🔑 Özellikler

- **Gerçek zamanlı yüz algılama** — MediaPipe Face Detection ile kameradan anlık tespit
- **Yüz tanıma** — `face_recognition` (dlib ResNet) ile 128 boyutlu yüz vektörü çıkarımı ve mesafe tabanlı eşleştirme
- **Kalıcı veritabanı** — İsim, yüz vektörü ve küçük önizleme resmi SQLite'ta (`faces.db`) saklanır
- **Yüz yönetimi** — Kaydetme, silme, arama, sağ tık menüsüyle tekil dışa aktarma
- **Dışa aktarma** — Yüz verileri ve loglar JSON / CSV olarak
- **Arayüz** — CustomTkinter ile geniş kamera alanı, canlı yüz listesi, renk kodlu ve zaman damgalı log paneli, açık/koyu tema
- **Ayarlar** — Eşleşme eşiği (varsayılan `0.6`), log limiti ve tema uygulama içinden değiştirilebilir

## ⚙️ Nasıl çalışır?

```
Kamera karesi ──► MediaPipe (yüz kutusu) ──► face_recognition (128-d vektör)
                                                   │
                         SQLite'taki vektörlerle Öklid mesafesi
                                                   │
                         mesafe < eşik ? isim : "Unknown"
```

Performans için algılama her 3 karede bir yapılır; aradaki karelerde son sonuçlar çizilir.

## 🚀 Kurulum

Python **3.11** önerilir.

```bash
git clone https://github.com/Mert4449/FaceVision.git
cd FaceVision
python -m venv venv
venv\Scripts\activate        # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

> ⚠️ `face_recognition`, **dlib** kütüphanesine bağlıdır ve kurulurken derlenir. Windows'ta önce [CMake](https://cmake.org/download/) ve Visual Studio "C++ ile masaüstü geliştirme" araçlarının kurulu olması gerekir. Sorun yaşarsanız hazır derlenmiş bir dlib wheel'i kullanabilirsiniz.

## ▶️ Kullanım

```bash
python FaceVision.py
```

1. Kameraya bakın; tanınmayan yüzler **Unknown** olarak işaretlenir.
2. Alt kısımdaki kutuya bir isim yazıp **💾 Save Face**'e basın.
3. Kayıtlı yüzler sağ paneldeki listede görünür; sağ tıklayarak silebilir veya dışa aktarabilirsiniz.

## 📁 Proje yapısı

```
FaceVision/
├── FaceVision.py      # Uygulamanın tamamı (veritabanı, arayüz, tanıma döngüsü)
├── requirements.txt
└── README.md
```

Çalışma sırasında oluşan `faces.db` ve dışa aktarma dosyaları kişisel veri içerdiği için `.gitignore` ile repoya eklenmez.

## 🗺️ Yol haritası

- [ ] Kodu modüllere ayırmak (`db.py`, `recognizer.py`, `ui.py`)
- [ ] Birden fazla tanınmayan yüzü aynı anda kaydedebilme
- [ ] Giriş/çıkış kaydı (yoklama) modu

## 👤 Geliştirici

**Mert Sezer** — Özyeğin Üniversitesi, Endüstri Mühendisliği · [GitHub](https://github.com/Mert4449)
