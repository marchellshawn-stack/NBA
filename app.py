from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"

def load_json(name):
    path = MODELS / name
    if not path.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def scaled(values, mean, scale):
    x = np.asarray(values, dtype=float)
    s = np.asarray(scale, dtype=float)
    s = np.where(s == 0, 1.0, s)
    return (x - np.asarray(mean, dtype=float)) / s

def logistic_predict(model, values):
    z = float(np.dot(scaled(values, model['scaler_mean'], model['scaler_scale']), model['coefficients']) + model['intercept'])
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + math.exp(-z))

def regression_predict(model, values):
    z = scaled(values, model['scaler_mean'], model['scaler_scale'])
    return float(np.dot(z, model['coefficients']) + model['intercept'])

def cluster_predict(model, values):
    z = scaled(values, model['scaler_mean'], model['scaler_scale'])
    centers = np.asarray(model['centers'], dtype=float)
    return int(np.argmin(np.sum((centers-z)**2, axis=1)))

st.set_page_config(page_title="NBA Analytics Dashboard", page_icon="🏀", layout="wide")
st.title("🏀 NBA Analytics Dashboard")
st.write("Dashboard ini menggunakan satu model terbaik dari setiap pendekatan: K-Means, Logistic Regression, Lasso Regression, dan Simple Exponential Smoothing.")

try:
    clustering = load_json('clustering.json')
    classification = load_json('classification.json')
    regression = load_json('regression.json')
    time_series = load_json('time_series.json')
    metrics = json.loads((BASE/'metrics.json').read_text(encoding='utf-8'))
except Exception as exc:
    st.error(f"Gagal memuat konfigurasi model: {type(exc).__name__}: {exc}")
    st.stop()

# Data check and overview
csv_path=BASE/'NBA_GAMES.csv'
if not csv_path.is_file():
    st.error('NBA_GAMES.csv tidak ditemukan di folder utama repository.')
    st.stop()
games=pd.read_csv(csv_path)
c1,c2,c3=st.columns(3)
c1.metric('Jumlah baris NBA Games', f"{len(games):,}")
c2.metric('Jumlah tim', f"{games['Team_ID'].nunique():,}")
c3.metric('Rentang tanggal', f"{games['GAME_DATE_REAL'].min()} – {games['GAME_DATE_REAL'].max()}")

tab1,tab2,tab3,tab4=st.tabs(['Clustering','Classification','Regression','Time Series'])
with tab1:
    st.subheader('K-Means — Pengelompokan Tim')
    st.write('Masukkan statistik rata-rata sebuah tim untuk melihat cluster terdekat.')
    vals=[]
    cols=st.columns(3)
    defaults=[110,0.46,0.36,44,25,14]
    for i,feat in enumerate(clustering['features']):
        with cols[i%3]: vals.append(st.number_input(feat, value=float(defaults[i]), key='cl_'+feat))
    cluster=cluster_predict(clustering,vals)
    st.success(f'Hasil prediksi: **Cluster {cluster+1}**')
    st.caption(f"Evaluasi: Silhouette {metrics['clustering']['silhouette']:.3f} | Davies-Bouldin {metrics['clustering']['davies_bouldin']:.3f}")
    team_df=pd.DataFrame({'Team_ID':clustering['team_ids'],'Cluster':np.array(clustering['team_labels'])+1})
    st.dataframe(team_df, use_container_width=True, hide_index=True)
with tab2:
    st.subheader('Logistic Regression — Prediksi Hasil Pertandingan')
    st.warning('Input menggunakan statistik pertandingan yang sudah selesai. Model ini bukan prediksi sebelum pertandingan dimulai.')
    vals=[]; cols=st.columns(3)
    defaults={'FGA':85,'FG_PCT':0.46,'FG3A':35,'FG3_PCT':0.36,'FTA':22,'FT_PCT':0.78,'OREB':10,'DREB':33,'AST':25,'STL':7,'BLK':5,'TOV':14,'PF':20}
    for i,feat in enumerate(classification['features']):
        with cols[i%3]: vals.append(st.number_input(feat,value=float(defaults[feat]),key='clsf_'+feat))
    p=logistic_predict(classification,vals)
    st.metric('Probabilitas menang',f'{p*100:.1f}%')
    st.success('Prediksi: MENANG' if p>=classification['threshold'] else 'Prediksi: KALAH')
    st.caption(' | '.join([f'{k.upper()}: {v:.3f}' for k,v in metrics['classification'].items()]))
with tab3:
    st.subheader('Lasso Regression — Estimasi Points')
    st.write('Masukkan statistik pertandingan untuk mengestimasi jumlah poin (PTS).')
    vals=[]; cols=st.columns(3)
    defaults={'FGA':85,'FG_PCT':0.46,'FG3A':35,'FG3_PCT':0.36,'FTA':22,'FT_PCT':0.78,'OREB':10,'DREB':33,'AST':25,'STL':7,'BLK':5,'TOV':14,'PF':20}
    for i,feat in enumerate(regression['features']):
        with cols[i%3]: vals.append(st.number_input(feat,value=float(defaults[feat]),key='reg_'+feat))
    estimate=regression_predict(regression,vals)
    st.metric('Estimasi PTS',f'{estimate:.1f}')
    st.caption(f"RMSE: {metrics['regression']['rmse']:.3f} | MAE: {metrics['regression']['mae']:.3f} | R²: {metrics['regression']['r2']:.4f}")
with tab4:
    st.subheader('Simple Exponential Smoothing — Time Series')
    horizon=st.slider('Jumlah hari ke depan',1,30,7)
    forecast=np.repeat(float(time_series['last_level']),horizon)
    dates=pd.date_range(pd.to_datetime(time_series['last_date'])+pd.Timedelta(days=1),periods=horizon,freq='D')
    hist=pd.Series(time_series['daily_values'],index=pd.to_datetime(time_series['daily_dates']),name='Rata-rata PTS')
    fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(hist.index,hist.values,label='Data aktual')
    ax.plot(dates,forecast,label='Forecast SES',linestyle='--')
    ax.set_xlabel('Tanggal'); ax.set_ylabel('Rata-rata PTS'); ax.legend(); ax.grid(alpha=.2)
    st.pyplot(fig); plt.close(fig)
    st.caption(f"Alpha: {time_series['alpha']:.4f} | MAE: {metrics['time_series']['mae']:.3f} | RMSE: {metrics['time_series']['rmse']:.3f} | MAPE: {metrics['time_series']['mape_percent']:.2f}%")

with st.expander('Catatan metodologi dan evaluasi'):
    st.write('Model clustering dibangun dari rata-rata statistik per tim. Classification dan regression menggunakan statistik box score pertandingan yang telah selesai, sehingga hasilnya tidak boleh dianggap sebagai prediksi pra-pertandingan.')
    st.write('Model disimpan sebagai file JSON berisi parameter numerik. Aplikasi tidak menggunakan pickle/joblib dan tidak perlu melakukan training ulang saat startup.')
    st.json(metrics)
