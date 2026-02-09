import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from surveillance_system import SurveillanceSystem

# Page Configuration
st.set_page_config(
    page_title="Akıllı Güvenlik Sistemi",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main { background-color: #0e1117; }
        .stMetric { background-color: #262730; padding: 15px; border-radius: 10px; text-align: center; }
        h1, h2, h3 { color: #fafafa; }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🛠️ Ayarlar")
st.sidebar.markdown("---")
camera_index = st.sidebar.selectbox("Kamera Seçimi", options=[0, 1, 2], index=0)
sensitivity = st.sidebar.slider("Hassasiyet (Düşük = Daha Kolay Tanıma)", 1, 10, 3)
st.sidebar.info("Geliştirici: Enes\nProje: TEKNOFEST 2026")

# Main Title
st.title("🛡️ Akıllı Güvenlik ve Sosyal Analiz Sistemi")
st.markdown("### TEKNOFEST İnsanlık Yararına Teknoloji")

# Initialize System
@st.cache_resource
def load_system():
    return SurveillanceSystem()

try:
    system = load_system()
except Exception as e:
    st.error(f"Model yüklenirken hata oluştu: {e}")
    st.stop()

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📡 Canlı Kamera Akışı")
    run_camera = st.checkbox("Kamerayı Başlat", value=True)
    video_placeholder = st.empty()

with col2:
    st.subheader("📊 Anlık İstatistikler")
    kisi_sayisi_metric = st.empty()
    ortalama_yas_metric = st.empty()
    hakim_duygu_metric = st.empty()
    st.markdown("---")
    st.subheader("📈 Duygu Dağılımı")
    chart_placeholder = st.empty()

# Camera Loop
cap = cv2.VideoCapture(camera_index)

# Optimisation
frame_count = 0
skip_frames = 1 # Process every 2nd frame for stats to stay smooth

while run_camera:
    ret, frame = cap.read()
    if not ret:
        st.warning(f"Kamera (ID: {camera_index}) açılamadı.")
        break
    
    frame_count += 1
    
    if frame_count % (skip_frames + 1) == 0:
        processed_frame, stats = system.detect(frame, min_neighbors=sensitivity)
        video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
        
        # Update UI
        kisi_sayisi_metric.metric("👥 Toplam Kişi", stats['person_count'])
        ortalama_yas_metric.metric("🎂 Ortalama Yaş", f"{stats['avg_age']}" if stats['person_count'] > 0 else "-")
        hakim_duygu_metric.metric("🎭 Hakim Duygu", stats['dominant_emotion'])
        
        df_emotions = pd.DataFrame.from_dict(stats['emotion_counts'], orient='index', columns=['Sayı'])
        chart_placeholder.bar_chart(df_emotions)
    else:
        # Just update the visual feed for smoothness
        video_placeholder.image(frame, channels="BGR", use_column_width=True)

cap.release()
