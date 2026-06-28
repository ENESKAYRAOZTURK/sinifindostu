import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from surveillance_system import SurveillanceSystem

# Page Configuration
st.set_page_config(
    page_title="Sınıfın Dostu",
    page_icon="🤖",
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


def check_login():
    if st.session_state["username"] == "admin" and st.session_state["password"] == "admin":
        st.session_state["logged_in"] = True
    else:
        st.session_state["login_error"] = "Hatalı kullanıcı adı veya şifre!"

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.markdown("<p style='text-align: center;'><img src='https://upload.wikimedia.org/wikipedia/commons/c/cd/Teknofest_logo.svg' width='300'></p>", unsafe_allow_html=True)
        st.markdown("<h2 style='text-align: center; color: #E73A3A;'>Takım Adı: Teknolojik Canlar</h2>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center;'>Sisteme Giriş</h3>", unsafe_allow_html=True)
        
        with st.form("login_form"):
            st.text_input("Kullanıcı Adı", key="username")
            st.text_input("Şifre", type="password", key="password")
            submit = st.form_submit_button("Giriş Yap", on_click=check_login)
            
        if st.session_state.get("login_error"):
            st.error(st.session_state["login_error"])
else:
    # Sidebar
    st.sidebar.title("🛠️ Ayarlar")
    st.sidebar.markdown("---")
    camera_index = st.sidebar.selectbox("Kamera Seçimi", options=[0, 1, 2], index=0)
    sensitivity = st.sidebar.slider("Hassasiyet (Düşük = Daha Kolay Tanıma)", 1, 10, 3)

    # Analysis Export Section
    st.sidebar.markdown("---")
    st.sidebar.subheader("📈 Veri Analizi")
    if 'history' not in st.session_state:
        st.session_state['history'] = []

    if st.sidebar.button("🗑️ Veriyi Sıfırla"):
        st.session_state['history'] = []
        st.sidebar.success("Veri sıfırlandı!")

    if st.session_state['history']:
        df_history = pd.DataFrame(st.session_state['history'])
        csv = df_history.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button(
            label="📥 Analizi İndir (CSV)",
            data=csv,
            file_name=f"analiz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime='text/csv',
        )
        st.sidebar.info(f"Kayıtlı Veri: {len(st.session_state['history'])} kare")

    st.sidebar.markdown("---")
    st.sidebar.info("Geliştirici: Enes\nProje: Sınıfın Dostu")

    # Main Title
    st.title("🤖 Sınıfın Dostu")
    st.markdown("### Duygu ve Sosyal Analiz Sistemi")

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
        st.subheader("🎥 Sınıf Gözlem Ekranı")
        run_camera = st.checkbox("Gözlemi Başlat", value=True)
        video_placeholder = st.empty()

    with col2:
        st.subheader("📊 Anlık İstatistikler")
        kisi_sayisi_metric = st.empty()
        ortalama_yas_metric = st.empty()
        hakim_duygu_metric = st.empty()
        st.markdown("---")
        st.subheader("📈 Duygu Dağılımı")
        chart_placeholder = st.empty()

    # Processing Mode Selection
    mode = st.sidebar.radio("Görüntü Alma Yöntemi", ["Web Kamerası (İnternet/Telefon)", "Yerel Kamera (Sadece Sunucu)"])

    if mode == "Web Kamerası (İnternet/Telefon)":
        st.info("Web üzerinden veya telefondan giriyorsanız bu modu kullanın. Kameraya izin verip fotoğraf çektiğinizde analiz yapılacaktır.")
        camera_image = st.camera_input("Sınıfın Fotoğrafını Çek")
    
        if camera_image is not None:
            # Convert uploaded image to OpenCV format
            bytes_data = camera_image.getvalue()
            cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        
            processed_frame, stats = system.detect(cv2_img, min_neighbors=sensitivity)
            video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
        
            # Record history
            if stats['person_count'] > 0:
                record = {
                    'timestamp': datetime.now().strftime('%H:%M:%S'),
                    'person_count': stats['person_count'],
                    'avg_age': stats['avg_age'],
                    'dominant_emotion': stats['dominant_emotion']
                }
                record.update(stats['emotion_counts'])
                st.session_state['history'].append(record)
            
            # Update UI
            kisi_sayisi_metric.metric("👥 Toplam Kişi", stats['person_count'])
            ortalama_yas_metric.metric("🎂 Ortalama Yaş", f"{stats['avg_age']}" if stats['person_count'] > 0 else "-")
            hakim_duygu_metric.metric("🎭 Hakim Duygu", stats['dominant_emotion'])
        
            # Negative Emotion Alert (>50%)
            if stats['person_count'] > 0:
                negative_emotions = ['Kızgın', 'Korku', 'Üzgün']
                neg_count = sum(stats['emotion_counts'].get(emo, 0) for emo in negative_emotions)
                neg_percent = (neg_count / stats['person_count']) * 100
            
                if neg_percent > 50:
                    st.warning(f"⚠️ **DİKKAT! Sınıf Mutsuz!** (Olumsuz Duygu: %{neg_percent:.1f})")
                    st.markdown(f"""
                        <div style='background-color: #ff4b4b; padding: 10px; border-radius: 5px; color: white; border-left: 5px solid #8B0000;'>
                            <strong>Sınıf Durumu:</strong> Çoğunluk (%{neg_percent:.1f}) şu an olumsuz duygular içinde.
                        </div>
                    """, unsafe_allow_html=True)

            df_emotions = pd.DataFrame.from_dict(stats['emotion_counts'], orient='index', columns=['Sayı'])
            chart_placeholder.bar_chart(df_emotions)

    else:
        # Local Camera Loop (cv2.VideoCapture)
        cap = cv2.VideoCapture(camera_index)
    
        # Optimisation
        frame_count = 0
        skip_frames = 1 # Process every 2nd frame for stats to stay smooth
    
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                st.warning(f"Kamera (ID: {camera_index}) açılamadı. Lütfen Web Kamerası moduna geçin.")
                break
        
            frame_count += 1
        
            if frame_count % (skip_frames + 1) == 0:
                processed_frame, stats = system.detect(frame, min_neighbors=sensitivity)
                video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
            
                # Record history
                if stats['person_count'] > 0:
                    record = {
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'person_count': stats['person_count'],
                        'avg_age': stats['avg_age'],
                        'dominant_emotion': stats['dominant_emotion']
                    }
                    # Add emotion counts to record
                    record.update(stats['emotion_counts'])
                    st.session_state['history'].append(record)
                
                    # Limit history to prevent OOM
                    if len(st.session_state['history']) > 5000:
                        st.session_state['history'].pop(0)
    
                # Update UI
                kisi_sayisi_metric.metric("👥 Toplam Kişi", stats['person_count'])
                ortalama_yas_metric.metric("🎂 Ortalama Yaş", f"{stats['avg_age']}" if stats['person_count'] > 0 else "-")
                hakim_duygu_metric.metric("🎭 Hakim Duygu", stats['dominant_emotion'])
            
                # Negative Emotion Alert (>50%)
                if stats['person_count'] > 0:
                    negative_emotions = ['Kızgın', 'Korku', 'Üzgün']
                    neg_count = sum(stats['emotion_counts'].get(emo, 0) for emo in negative_emotions)
                    neg_percent = (neg_count / stats['person_count']) * 100
                
                    if neg_percent > 50:
                        st.warning(f"⚠️ **DİKKAT! Sınıf Mutsuz!** (Olumsuz Duygu: %{neg_percent:.1f})")
                        st.markdown(f"""
                            <div style='background-color: #ff4b4b; padding: 10px; border-radius: 5px; color: white; border-left: 5px solid #8B0000;'>
                                <strong>Sınıf Durumu:</strong> Çoğunluk (%{neg_percent:.1f}) şu an olumsuz duygular içinde.
                            </div>
                        """, unsafe_allow_html=True)
    
                df_emotions = pd.DataFrame.from_dict(stats['emotion_counts'], orient='index', columns=['Sayı'])
                chart_placeholder.bar_chart(df_emotions)
            else:
                # Just update the visual feed for smoothness
                video_placeholder.image(frame, channels="BGR", use_column_width=True)
    
        cap.release()
