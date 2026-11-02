# IAQ New NN (Indoor Air Quality Monitoring & Neural Network Inference)

Proyek pemantauan kualitas udara dalam ruangan (Indoor Air Quality / IAQ) berbasis **ESP32-S3** dengan integrasi **TensorFlow Lite for Microcontrollers (TFLite Micro)** untuk klasifikasi dan peramalan (*forecasting*) kualitas udara.

---

## 🚀 Fitur Utama

- **Akuisisi Data Multisensor**:
  - Sensirion SCD30: $CO_2$, Suhu, Kelembaban
  - Sensirion SPS30: PM1.0, PM2.5, PM10
  - Sensirion SHT85: Suhu & Kelembaban Presisi Tinggi
  - Sensor Gas: $SO_2$, $NO_2$, $CO$, TVOC, $O_3$
- **On-Device Machine Learning (Edge AI)**:
  - Klasifikasi kualitas udara (*Bad, Excellent, Good, Worst*) menggunakan model TensorFlow Lite.
  - Peramalan tren kualitas udara (*Forecasting*) berbasis buffer deret waktu (*time steps = 10, features = 8*).
- **Indikator Visual & Audio**:
  - LED Indikator WS2812 (FastLED) untuk status prediksi & debug.
  - Buzzer alarm.
- **Konfigurasi Wi-Fi Dinamis (WiFiManager)**:
  - Tidak perlu hardcode SSID/Password Wi-Fi.
  - Auto-connect ke Wi-Fi yang tersimpan di NVS (Flash).
  - Masuk ke Captive Portal `IAQ-Device-Setup-2` otomatis jika Wi-Fi tidak ditemukan.
  - **Manual Trigger Portal**:
    1. **Tombol Fisik**: Tahan tombol saat proses booting perangkat.
    2. **Double Power-Cycle (Cabut-Colok)**: Matikan lalu nyalakan perangkat dengan cepat untuk memaksa masuk ke portal konfigurasi.
- **Konektivitas IoT**:
  - Transmisi data telemetri dan hasil inferensi AI secara *real-time* ke **Adafruit IO via MQTT**.
  - Arsitektur multitasking menggunakan **FreeRTOS**.

---

## 🛠️ Persyaratan & Hardware

- **Board**: ESP32-S3 (misal: 4D Systems gen4-ESP32S3-43T / gen4-ESP32S3 R8N16)
- **Framework**: Arduino via PlatformIO
- **Sensors**: SCD30, SPS30, SHT85, Analog Gas Sensors

---

## 📶 Panduan Konfigurasi Wi-Fi

1. Saat perangkat menyala pertama kali atau berpindah lokasi, perangkat akan memancarkan hotspot:
   - **SSID**: `IAQ-Device-Setup-2`
   - **Password**: `12345678`
2. Hubungkan smartphone / PC ke hotspot tersebut.
3. Halaman Captive Portal akan terbuka otomatis (atau buka browser ke `192.168.4.1`).
4. Pilih Wi-Fi lokal, masukkan password, lalu klik Simpan. ESP32-S3 akan restart dan otomatis terhubung.

---

## 📦 Setup & Kompilasi

1. Clone repositori ini:
   ```bash
   git clone <URL_REPOSITORY>
   cd IAQ_New_NN_Abu
   ```
2. Buka folder proyek di **VS Code** dengan ekstensi **PlatformIO**.
3. Build dan Upload ke board ESP32-S3:
   ```bash
   pio run -t upload
   ```
