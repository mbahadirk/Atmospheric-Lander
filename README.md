# Atmospheric Lander — RL ile İniş Yapmayı Öğrenen Uzay Aracı

2D atmosferik lander simülatörü. Sıfırdan yazılmış bir **PPO (Proximal Policy Optimization)**
ajanı, dört aşamalı bir **curriculum** (CALM → WINDY → STORMY → HURRICANE) boyunca platforma
yumuşak iniş yapmayı öğrenir. Tüm fizik (yerçekimi, itki, yakıt yanması, açısal momentum,
rüzgâr/türbülans) ve görselleştirme (gökyüzü gradient'i, yıldızlar, alev, parçacıklar, HUD)
elle yazılmıştır — `stable-baselines3` veya benzeri kütüphaneler **kullanılmaz**.

```
+──────────────────────────────────────────────────────────────────+
|  FLIGHT DATA               🚀                       WEATHER      |
|  VY  +1.34 m/s            /│\                       STORMY       |
|  VX  -0.42 m/s           ///│\\\                    WX  +6.21    |
|  ALT     312 px         /// │ \\\                   WY  -1.10    |
|  ANG    +3.4 deg        \\\ │ ///                   TURB ████░   |
|  FUEL    387 kg          \\\│///                                 |
|  SPD ████░░░░░            \ │ /                       N          |
|  FUEL ████████             \│/                       /│\         |
|  THRUST                  ===▼===                    /─┼─\        |
|  MAIN ████████░░░         🔥🔥🔥                    \ │ /        |
|  L ███   R ░░             🔥🔥                       \│/         |
|                            🔥                                    |
|                                                                  |
|  ──────────────────────────────  ⊥⊥⊥⊥⊥ ────────────────────────  |
|                                  X                               |
| EP 142  STEP 487  REW +84.5  SUCCESS 64%  STAGE 1   TOTAL 612k  |
+──────────────────────────────────────────────────────────────────+
```

---

## İçindekiler

1. [Hızlı Başlangıç](#hızlı-başlangıç)
2. [Kurulum](#kurulum)
3. [Çalıştırma Modları](#çalıştırma-modları)
4. [Komut Satırı Argümanları](#komut-satırı-argümanları)
5. [Mimari & Dizin Yapısı](#mimari--dizin-yapısı)
6. [Fizik Motoru](#fizik-motoru)
7. [Gözlem ve Eylem Uzayları](#gözlem-ve-eylem-uzayları)
8. [Reward Shaping](#reward-shaping)
9. [Curriculum Aşamaları](#curriculum-aşamaları)
10. [PPO Hyperparametreleri](#ppo-hyperparametreleri)
11. [HUD ve Görselleştirme](#hud-ve-görselleştirme)
12. [Eğitim İpuçları & Beklenen Performans](#eğitim-i̇puçları--beklenen-performans)
13. [Loglar ve Görselleştirme](#loglar-ve-görselleştirme)
14. [Sorun Giderme](#sorun-giderme)
15. [Geliştirme Notları](#geliştirme-notları)

---

## Hızlı Başlangıç

```bash
# Bağımlılıkları kur (Python 3.12 önerilir)
pip install -r requirements.txt

# Görsel pencereyle eğit (yavaş, ama her şeyi görürsün)
python main.py --mode train

# Headless 4-env paralel eğit (hızlı, pencere yok)
python main.py --mode train-fast --steps 500000

# Eğitilmiş modelini izle
python main.py --mode render --model models/final.pt --episodes 5
```

> **Windows kullanıcıları için not:** `python` komutu sistemde yanlış sürüm olabilir (3.13/3.14
> numpy'sız gelir). Açıkça **Python 3.12** ile çağırın:
> ```
> "C:/Users/<user>/AppData/Local/Programs/Python/Python312/python.exe" main.py --mode train
> ```

---

## Kurulum

### Gerekenler

- **Python 3.12** (3.10-3.12 arası uyumlu)
- ~500 MB disk alanı (modeller + loglar)
- Ekran kartı **opsiyonel** — CUDA varsa eğitim ~3-4× hızlanır, yoksa CPU yeterli

### Sanal ortam (önerilir)

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Bağımlılıklar

```bash
pip install -r requirements.txt
```

`requirements.txt` içeriği:

| Paket | Sürüm | Ne için |
|---|---|---|
| `numpy` | ≥ 1.26 | Vektör/matris işlemleri, observation arrays |
| `torch` | ≥ 2.1 | PPO ağı (Actor-Critic) |
| `pygame` | ≥ 2.5 | Görselleştirme + HUD |
| `gymnasium` | ≥ 0.29 | Standart RL ortam arayüzü |

### Doğrulama

```bash
# Fizik testi (terminal çıktısı)
python test_env.py

# Pygame penceresi 3 saniye açılır, otomatik kapanır
python smoke_test.py
```

İkisi de **ENV OK** / **Smoke test passed** mesajıyla bitiyorsa kurulum tamam.

---

## Çalıştırma Modları

`main.py` beş çalışma modunu destekler. **Modu** `--mode` ile seçersin.

### `--mode train` — Görsel eğitim (tek env, pencere açık)

Tek ortam ana proseste çalışır, pygame penceresi her adımda günceller. Roketi gerçek zamanlı
izleyerek ajan iyileşmesini görebilirsin. Çoklu prosesin aksine yavaştır (~60 step/sn) ama
her şey gözünün önündedir.

```bash
python main.py --mode train
python main.py --mode train --steps 200000        # 200k adımda kes
```

> **Eğitim hızı vs görsellik:** [utils/config.py](utils/config.py) içindeki
> `VISUAL_RENDER_EVERY` değeri kaç fizik adımında bir ekranın yenileneceğini belirler.
> 1 = her adım çiz (varsayılan), 5 = her 5 adımda bir çiz (5× hızlanır, hareket biraz takılır).

### `--mode train-fast` — Headless paralel eğitim (4 env, pencere yok)

Subprocess tabanlı VecEnv ile **N=4** ortam paralel koşar. Pygame penceresi açılmaz.
Maksimum verimlilik için bu modu kullan.

```bash
python main.py --mode train-fast
python main.py --mode train-fast --steps 1000000  # 1M adım
```

CPU üzerinde tipik throughput: **~2400 step/sn** (4 env paralel).

### `--mode eval` — Sessiz değerlendirme (metin çıktısı)

Eğitilmiş bir modeli pencere açmadan oynatır, başarı oranını terminale yazar.

```bash
python main.py --mode eval --episodes 50
python main.py --mode eval --model models/checkpoint_ep00200.pt --episodes 100
```

Çıktı:
```
Ep   1  SUCCESS ✓  reward  +185.2  steps  342
Ep   2  CRASH   ✗  reward   -73.4  steps  128
...
=============================================
Result: 41/50 landings (82.0%)
```

### `--mode render` — Eğitilmiş modeli görsel oynat

Pygame penceresi + HUD ile modelin neler yaptığını izle.

```bash
python main.py --mode render --episodes 5
python main.py --mode render --stage 2 --episodes 10  # STORMY hava
```

### `--mode demo` — En zor zorlukta gösteri

`--stage 3` (HURRICANE) ile `--mode render`'ın kısayolu.

```bash
python main.py --mode demo --episodes 3
```

---

## Komut Satırı Argümanları

| Argüman | Tür | Varsayılan | Açıklama |
|---|---|---|---|
| `--mode` | string | `train` | `train` / `train-fast` / `eval` / `render` / `demo` |
| `--model` | path | `models/final.pt` | Yüklenecek checkpoint dosyası |
| `--steps` | int | `3_000_000` | Toplam eğitim adımı (override) |
| `--episodes` | int | `10` | eval/render/demo için bölüm sayısı |
| `--stage` | int | `0` | render/demo için curriculum aşaması (0-3) |

---

## Mimari & Dizin Yapısı

```
atmospheric lander/
├── main.py                   # Giriş noktası, --mode dispatch
├── README.md                 # (bu dosya)
├── requirements.txt
│
├── env/                      # Simülasyon
│   ├── lander_env.py         # Gymnasium env, observation/reward
│   ├── physics.py            # Rigid-body 2D fiziği (y↓ koordinat)
│   ├── weather.py            # CALM/WINDY/STORMY/HURRICANE rüzgâr modelleri
│   ├── terrain.py            # Prosedürel arazi + iniş platformu
│   └── renderer.py           # Pygame renderer (sky + sprite + HUD)
│
├── agent/                    # PPO uygulaması
│   ├── ppo_agent.py          # PPO döngüsü (clip + GAE + Huber + entropy)
│   ├── networks.py           # ActorCritic (shared backbone, Gaussian policy)
│   └── replay_buffer.py      # Rollout buffer, GAE hesaplaması
│
├── training/
│   ├── trainer.py            # _visual_train + _fast_train
│   └── curriculum.py         # 4 aşamalı curriculum yöneticisi
│
├── utils/
│   ├── config.py             # Tüm hyperparametreler tek yerde
│   └── logger.py             # CSV loglayıcı (logs/run_*.csv)
│
├── test_env.py               # Hızlı fizik sanity testi (text)
├── smoke_test.py             # 180 frame'lik renderer testi
│
├── models/                   # checkpoint_ep*.pt + final.pt buraya
└── logs/                     # run_<timestamp>.csv buraya
```

---

## Fizik Motoru

[env/physics.py](env/physics.py) sıfırdan yazılmış 2D rigid-body fiziği uygular.

### Koordinat sistemi

Pygame standardı: **y↓**. Tüm vektörel ifadeler bu konvansiyona uyar.

| Sembol | Anlam |
|---|---|
| `x` | sağa pozitif |
| `y` | aşağı pozitif (pygame standardı) |
| `θ` (angle) | 0 → roket dik (burun -y'ye); pozitif → ekrana göre saat yönü |
| Yerçekimi | +y yönünde (`mass * g`) |

Body→world rotasyon matrisi (ekran koordinatlarında saat yönünde θ kadar dönme):

```
[ cos θ  −sin θ ]
[ sin θ   cos θ ]
```

Bu sayede burun gövdesi `(0, −hh)` body-frame'inde, world'de `(hh·sinθ, −hh·cosθ)` olur;
nozzle çıkışı `(0, +hh)` body, world'de `(−hh·sinθ, +hh·cosθ)` — fizik ve renderer aynı
matrisi kullanır, alev her zaman fiilen meme'den çıkar.

### Kuvvet bütçesi (her tick)

```
F_thrust   = main_cmd · MAIN_THRUST · ( sinθ, −cosθ )
F_side     = (left_cmd − right_cmd) · SIDE_THRUST · ( cosθ, sinθ )
F_weather  = ( wind_x, wind_y ) · WIND_FORCE_COEF
F_gravity  = ( 0, mass · g )

a = ( F_thrust + F_side + F_weather + F_gravity ) / mass
```

### Yakıt + kütle

```
fuel_used = main_cmd · FUEL_MAIN + (|left_cmd| + |right_cmd|) · FUEL_SIDE
mass      = LANDER_MASS + (state.fuel + new_fuel) / 2     # adımın orta kütlesi
```

Yakıt biterse tüm thrust komutları sıfırlanır.

### Sonlanma şartları

- **landed** → her iki bacak platform üzerinde **VE** `speed < LAND_VEL_MAX (2.5 m/s)` **VE** `|angle| < LAND_ANG_MAX (~10°)`
- **crashed** → yere değdi ama landed değil; veya `speed > CRASH_VEL (6 m/s)` veya `|angle| > CRASH_ANG (~28°)`
- **out_of_bounds** → ekrandan çıktı
- **fuel_empty** → yakıt bitti, hâlâ havadayken
- **truncated** → 1000 adıma ulaştı

---

## Gözlem ve Eylem Uzayları

### Observation (12 boyut, [-1, 1] aralığında normalize)

| İndeks | Anlam | Aralık |
|---|---|---|
| 0  | x konumu (görünür alan içinde) | [−1, +1] |
| 1  | y konumu (üst=1, alt=0) | [0, 1] |
| 2  | x hızı | [−1, +1] (m/s, normalize) |
| 3  | y hızı | [−1, +1] |
| 4  | açı (radyan) | [−1, +1] (π'ye normalize) |
| 5  | açısal hız | [−1, +1] |
| 6  | sol bacak teması | {0, 1} |
| 7  | sağ bacak teması | {0, 1} |
| 8  | kalan yakıt oranı | [0, 1] |
| 9  | rüzgâr_x | [−1, +1] |
| 10 | rüzgâr_y | [−1, +1] |
| 11 | türbülans yoğunluğu | [0, 1] |

### Action (3 boyut, sürekli)

| İndeks | Anlam | Aralık |
|---|---|---|
| 0 | Ana motor itki | [0, 1] |
| 1 | Sol yan thruster | [−1, +1] |
| 2 | Sağ yan thruster | [−1, +1] |

Yan thruster'lar hem yan kuvvet hem tork üretir. Pozitif sol → roketi sağa iter ve saat yönünde döndürür.

---

## Reward Shaping

```
r_step  =   r_approach + r_vel + r_ang + r_fuel + r_alive
r_total =   Σ r_step  +  r_terminal

R_APPROACH_COEF · Δdistance         (potential-based, hedef'e yaklaşım)
R_VEL_COEF      · v²                (hız cezası, yumuşak)
R_ANG_COEF      · |angle|           (eğilme cezası)
R_FUEL_COEF     · thrust_usage      (yakıt cezası)
R_ALIVE_COEF                        (her adım küçük yaşam maliyeti)

terminal:
  +R_SUCCESS          başarı
  +R_SOFT_BONUS       yavaş iniş bonusu
  +R_CENTER_BONUS     platformun ortasına iniş bonusu
  +R_WEATHER_BONUS·M  zor havada başarı bonusu (M = weather mode)
  R_CRASH             çarpma
  R_OUT_OF_BOUNDS     ekrandan çıkma
  R_FUEL_EMPTY        yakıt bitirme
```

Tüm katsayılar [utils/config.py](utils/config.py) içinde tek yerde.

---

## Curriculum Aşamaları

| Aşama | Hava karışımı | Platform genişliği | İlerleme eşiği |
|---|---|---|---|
| **0 — Basic Landing (CALM)** | %100 CALM | 200 px | son 50 ep. ≥ %70 başarı |
| **1 — Windy Landing** | %30 CALM, %70 WINDY | 120 px | ≥ %60 başarı |
| **2 — Stormy Landing** | %10 CALM, %30 WINDY, %60 STORMY | 80 px | ≥ %50 başarı |
| **3 — Hurricane Mode** | %20 WINDY, %30 STORMY, %50 HURRICANE | 60 px | (son aşama) |

Her bölüm sonunda son N=50 episodun başarı oranı eşiği aşarsa bir sonraki aşamaya
otomatik geçer. Geçişlerde geçmiş temizlenir.

---

## PPO Hyperparametreleri

| Parametre | Değer | Not |
|---|---|---|
| Learning rate | `3e-4` | Adam, eps=1e-5 |
| γ (discount) | `0.99` | |
| GAE λ | `0.95` | |
| Clip ε | `0.2` | |
| Value coef | `0.5` | |
| Entropy coef | `0.01` | exploration |
| Max grad norm | `0.5` | gradient clipping |
| N_steps | `2048` | rollout buffer kapasitesi (env başına) |
| Batch size | `64` | minibatch |
| Epochs / update | `10` | aynı veri üzerinde |
| N_envs | `4` | sadece `train-fast` modunda |

### Ağ mimarisi

```
obs (12) → Linear(256) → Tanh → Linear(256) → Tanh ─┬─→ Actor head:  Linear(128) → Tanh → Linear(3)  → mean
                                                    │   log_std (öğrenilebilir parametre, eylem başına)
                                                    │
                                                    └─→ Critic head: Linear(128) → Tanh → Linear(1)  → V(s)
```

- Orthogonal init (gain=√2, actor son katman gain=0.01)
- Gaussian policy, action space'e clip
- Huber value loss

---

## HUD ve Görselleştirme

[env/renderer.py](env/renderer.py) tüm görseli çizer.

**Sol panel — uçuş telemetrisi:**
- VY / VX (renk: yeşil → sarı → kırmızı, hıza göre)
- ALT (yükseklik)
- ANG (açı, derece)
- FUEL (yakıt — bar tam başta dolu, ineşinde boşalır)
- SPD ve FUEL bar'ları
- THRUST / L / R çubukları
- L ve R bacak teması yuvarlakları (yeşil = temas, kırmızı = boşta)

**Sağ panel — hava durumu:**
- Mod adı (renk kodlu)
- WX / WY / SPD
- TURB bar'ı
- Pusula (yön + büyüklük oku)
- Türbülans dalga formu (mod rengiyle)

**Alt panel — eğitim metrikleri:**
- EP, STEP, REW, SUCCESS%, STAGE, TOTAL STEPS
- Stage rengiyle vurgu, son PPO update'in policy/value/entropy loss'ları

**Sahne katmanları:**
- 6 stop'lu gökyüzü gradient'i (uzay siyahı → atmosfer mavisi)
- 240 yıldız, sinüs tabanlı twinkle
- Lumpy arazi + raised platform (X işareti, yanıp sönen approach lights)
- Roket sprite'i (LANDER_WIDTH × LANDER_HEIGHT'tan türetilmiş)
- 4 katmanlı alev (beyaz → sarı → turuncu → kırmızı), random flicker, glow halo
- Yan thruster puff'ları
- Rüzgâr parçacıkları (rüzgârla sürüklenen 120 partikül)
- Hedefe noktalı dashed line

**Pencereyi kapatma:** ESC tuşu veya pencere kapama düğmesi → `train` modu güvenli şekilde
durur ve son model `models/final.pt`'ye kaydedilir.

---

## Eğitim İpuçları & Beklenen Performans

### Tipik throughput

| Donanım | `train` (1 env, görsel) | `train-fast` (4 env) |
|---|---|---|
| CPU 4-core | ~60 step/sn | **~2400 step/sn** |
| CPU 8-core | ~60 step/sn | ~3500 step/sn |
| + RTX GPU | aynı (renderer dar boğaz) | ~6000 step/sn |

### Süreler (`train-fast`, 4-core CPU)

| Hedef | Adım | Süre |
|---|---|---|
| Stage 0 öğren (~%80) | 500k | ~3-5 dakika |
| Stage 1 öğren | 1.2M | ~10 dakika |
| Stage 2 öğren | 2M | ~17 dakika |
| Stage 3 (Hurricane) | 3M+ | ~25-35 dakika |

### Sık karşılaşılan davranışlar

- **İlk 50k adım**: tamamen rastgele, her bölümde -800 ile -1000 arası reward
- **~100k adım civarı**: roket havada hover etmeyi öğrenir, reward -200 civarına çıkar
- **~300k adım**: platforma yöneliyor, ama hâlâ sert iniyor → crash
- **~500k**: ilk başarılı inişler, başarı %20 → %60'a tırmanır
- **~700k**: Stage 0 stabil, curriculum Stage 1'e geçer
- Stage geçişlerinde başarı **geçici olarak düşer** — bu beklenir, 100k-200k adımda toparlar

### Hızlandırma yolları

1. **`train-fast` kullan** — görseli atla, 40× hızlan
2. **`VISUAL_RENDER_EVERY=5`** — `train` modunda her 5 adımda bir çiz
3. **GPU**: `agent/ppo_agent.py` zaten `cuda` varsa otomatik kullanır
4. **`N_ENVS` artır** — `training/trainer.py:_fast_train` içinde `N_ENVS = 4`'ü 8/12 yap

---

## Loglar ve Görselleştirme

Her eğitim run'ı `logs/run_<timestamp>.csv` üretir. Sütunlar:

```
timestamp, episode, total_steps, episode_reward, episode_length,
success, success_rate_100, weather_mode, curriculum_stage,
policy_loss, value_loss, entropy_loss
```

### Eğri çizdirme

```python
import pandas as pd, matplotlib.pyplot as plt

df = pd.read_csv("logs/run_1715200000.csv")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
df["episode_reward"].rolling(100).mean().plot(ax=ax[0, 0], title="Reward (100-ep MA)")
df["success_rate_100"].plot(ax=ax[0, 1], title="Success rate (last 100)")
df["policy_loss"].plot(ax=ax[1, 0], title="Policy loss")
df["value_loss"].plot(ax=ax[1, 1], title="Value loss")
plt.tight_layout()
plt.savefig("training_curves.png")
```

---

## Sorun Giderme

| Belirti | Sebep | Çözüm |
|---|---|---|
| `ModuleNotFoundError: numpy` | Yanlış Python sürümü | Python 3.12 kullan; `pip install numpy` |
| `ModuleNotFoundError: gymnasium` | Bağımlılık eksik | `pip install -r requirements.txt` |
| Pencere açılıyor ama siyah | Eski renderer kalıntısı | `pip install --upgrade pygame` |
| Eğitim başlar, hiç öğrenmez | Eski versiyondaki buffer hatası | (Düzeltildi — son sürümü çek) |
| `Can't pickle local object` | Windows + multiprocessing | (Düzeltildi — worker module-level'a taşındı) |
| `UnicodeEncodeError` Windows konsolunda | Konsol encoding'i | `chcp 65001` ile UTF-8'e geç |
| GPU varken CPU kullanıyor | Torch CPU sürümü | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| Eğitim çok yavaş (~60 sps) | `train` (görsel) modu | `train-fast` kullan |

---

## Geliştirme Notları

- **Tüm hyperparametreler** [utils/config.py](utils/config.py) içinde toplandı.
  Reward katsayılarından ekran boyutuna kadar her şeyi tek noktadan değiştir.
- **Fizik konvansiyonu** [env/physics.py](env/physics.py) en üst yorumunda detaylı
  yazılı. Renderer aynı rotasyon matrisini kullandığı için sprite ve fizik gövdesi
  her açıda hizalı kalır.
- **PPO gerçekten öğreniyor mu?** Önceki sürümde `Trainer` kendi `RolloutBuffer`'ını
  oluşturuyor, ama `agent.update()` agent'ın **iç buffer**'ını kullanıyordu — iki buffer
  hiç bağlanmıyordu, yani PPO sıfırlanmış veriyle eğitiliyordu. Düzeltildi:
  trainer artık `agent.store(...)` çağırıyor, `agent.buffer.is_full` ile update tetikliyor.
- **Yeni hava modu eklemek**: [env/weather.py](env/weather.py) `WeatherMode` enum'una bir
  giriş ekle, `_init_mode` ve `step` içinde davranışı tanımla,
  [training/curriculum.py](training/curriculum.py) `STAGES` listesine yeni `Stage` ekle.
- **Yeni gözlem boyutu**: [utils/config.py](utils/config.py) `OBS_DIM` değerini güncelle,
  [env/lander_env.py](env/lander_env.py) `_obs()` ve observation space'i güncelle, ağ
  girişi otomatik şekillenir (config'ten okuyor).
- **Checkpoint'ten devam etme**: `agent.load(path)` mevcut, ama trainer şu anda otomatik
  resume etmiyor — ekleme bir kaç satır iş.
