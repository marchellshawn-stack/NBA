# NBA Analytics Dashboard

## Isi repository
- `app.py`: aplikasi Streamlit empat pendekatan analitik.
- `models/*.json`: parameter model dalam format JSON (tanpa pickle).
- `metrics.json`: metrik evaluasi model.
- `NBA_*.csv`: dataset sumber.

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ZIP ini ke root repository GitHub (jangan upload folder ZIP sebagai satu file).
2. Pastikan `app.py`, `requirements.txt`, `metrics.json`, empat CSV, dan folder `models/` berada di root sesuai struktur.
3. Buat/redeploy aplikasi dengan Main file path `app.py`.
4. Gunakan Python 3.12 pada pengaturan Advanced settings jika tersedia.

## Struktur
```
app.py
requirements.txt
README.md
metrics.json
NBA_GAMES.csv
NBA_PLAYER_GAMES.csv
NBA_PLAYERS.csv
NBA_TEAMS.csv
models/
  clustering.json
  classification.json
  regression.json
  time_series.json
```

## Catatan metodologi
Classification dan regression menggunakan statistik pertandingan yang sudah selesai. Karena itu, keduanya bukan prediksi pra-pertandingan. SES memproyeksikan nilai rata-rata poin tim harian dan menghasilkan forecast konstan sesuai karakteristik Simple Exponential Smoothing tanpa tren/musiman.
