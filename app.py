import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
from datetime import datetime

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Live Camera AI Tester", page_icon="📸", layout="wide")
st.title("📸 Uji Model Computer Vision via Kamera")
st.write("Ambil foto objek baru menggunakan kamera HP atau Webcam untuk diuji langsung oleh model AI.")

# 2. Load Model dengan Cache (Hemat RAM saat diakses banyak orang bersamaan)
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# 3. Inisialisasi Memori Sesi Pribadi Tiap Pengguna (Multi-user Isolation)
if "riwayat_pengujian" not in st.session_state:
    st.session_state.riwayat_pengujian = []

# 4. Pengaturan di Sidebar
st.sidebar.header("⚙️ Kontrol Pengujian")
conf_threshold = st.sidebar.slider(
    "Tingkat Keyakinan (Confidence)", 
    min_value=0.10, max_value=1.00, value=0.30, step=0.05
)

if st.sidebar.button("🗑️ Hapus Riwayat Sesi Ini"):
    st.session_state.riwayat_pengujian = []
    st.rerun()

# 5. Input Gambar (Utama: Kamera, Alternatif: Upload File)
tab_kamera, tab_upload = st.tabs(["📷 Ambil Foto dari Kamera", "📁 Unggah Gambar dari Galeri"])

gambar_input = None
sumber_label = ""

with tab_kamera:
    foto_kamera = st.camera_input("Arahkan kamera ke objek lalu klik 'Take Photo'")
    if foto_kamera is not None:
        gambar_input = Image.open(foto_kamera)
        sumber_label = "Kamera"

with tab_upload:
    file_upload = st.file_uploader("Pilih file gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file_upload is not None:
        gambar_input = Image.open(file_upload)
        sumber_label = "Upload"

# 6. Proses Prediksi AI & Tampilan Hasil
if gambar_input is not None:
    st.divider()
    
    with st.spinner("Model AI sedang menganalisis gambar baru..."):
        results = model.predict(source=gambar_input, conf=conf_threshold)
        result = results[0]
        # Konversi warna BGR ke RGB
        gambar_hasil = result.plot()[:, :, ::-1]

    # Tampilkan Perbandingan Berdampingan
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(gambar_input, use_container_width=True)
    with col2:
        st.subheader("Hasil Deteksi Model")
        st.image(gambar_hasil, use_container_width=True)

    # Ekstraksi Detail Deteksi
    boxes = result.boxes
    st.subheader("📋 Detail Hasil Pengujian")
    
    if len(boxes) > 0:
        daftar_objek = []
        for box in boxes:
            nama_kelas = model.names[int(box.cls[0])]
            skor = round(float(box.conf[0]) * 100, 2)
            daftar_objek.append(f"{nama_kelas} ({skor}%)")
            
            # Simpan ke riwayat sesi pengguna
            st.session_state.riwayat_pengujian.append({
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Sumber": sumber_label,
                "Objek Terdeteksi": nama_kelas,
                "Akurasi (%)": skor
            })
            
        st.success(f"Ditemukan **{len(boxes)} objek**: " + ", ".join(daftar_objek))
    else:
        st.warning("Tidak ada objek yang terdeteksi. Coba dekatkan kamera, perbaiki pencahayaan, atau turunkan nilai Confidence di sidebar.")

# 7. Tabel Riwayat Pengujian Pengguna (Tersimpan selama browser terbuka)
if len(st.session_state.riwayat_pengujian) > 0:
    st.divider()
    st.subheader("🕒 Riwayat Pengujian Kamera Anda")
    df_riwayat = pd.DataFrame(st.session_state.riwayat_pengujian)
    st.dataframe(df_riwayat, use_container_width=True, hide_index=True)
    
    csv_data = df_riwayat.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Unduh Semua Log Pengujian (CSV)",
        data=csv_data,
        file_name="log_uji_kamera_ai.csv",
        mime="text/csv"
    )
