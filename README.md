# Klasifikasi Pneumonia dari X-Ray Dada + Evaluasi Grad-CAM dan Grad-CAM++

![Aplikasi: skor pneumonia, X-ray dengan kotak radiolog, dan heatmap Grad-CAM](results/figures/aplikasi.png)

## Menjalankan aplikasi

Butuh Python 3.10–3.13. Dari folder ini:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Ketiga model (`models/app_*.pt`) dan 8 citra contoh sudah disertakan, jadi tidak perlu mengunduh dataset atau punya GPU.

Isi aplikasi:

- **Periksa X-ray**: pakai contoh atau unggah PNG/JPG/DICOM, lihat skor dan heatmap, lalu unduh hasilnya.
- **Bandingkan model**: X-ray yang sama dibaca DenseNet121, ResNet50, dan EfficientNet-B0.
- **Kinerja**: angka di data uji, dengan ambang yang bisa digeser untuk melihat kasus terlewat dan alarm palsu.
- **Tentang**: ringkasan proyek, batasan, dan sumber data.

**Supaya bisa dibuka lewat link:** masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub, pilih *Create app*,
isi repositori ini, branch `main`, dan file `app.py`, lalu *Deploy*.

## Mengulang eksperimen

**Di Google Colab (disarankan):** buka `pneumonia_gradcam_colab.ipynb` (semua tahap, termasuk pembanding tanpa pretrained)
atau `colab_latih_model.ipynb` (melatih satu model saja) di Colab, pilih runtime GPU, lalu Runtime → Run all. Keduanya memakai
`split.csv.gz` dari repositori ini dan memeriksa sidik jarinya, jadi pembagian datanya persis sama dengan laporan.
Dengan GPU ≥ 20 GB (L4/A100) ketiga model dilatih bersamaan (±1 jam di L4); di T4 dilatih satu per satu.

**Di komputer sendiri** (butuh GPU dan ±10 GB ruang kosong):

`requirements.txt` memasang PyTorch versi CPU di Linux supaya aplikasi ringan. Untuk melatih, pasang dulu PyTorch versi GPU dari
[pytorch.org](https://pytorch.org/get-started/locally/).

```powershell
python prepare_data.py          # unduh rilis lengkap RSNA (±4 GB), bagi per pasien
python train.py densenet121
python train.py resnet50          # baseline model
python train.py efficientnet_b0
python train.py densenet121 --scratch   # opsional: tanpa bobot ImageNet, untuk melihat manfaat pretrained
python evaluate.py              # results/metrics.json, results/test_predictions.csv, models/app_*.pt
python figures.py               # results/figures/*.png (jalankan setelah evaluate.py)
python test_project.py          # uji cepat fungsi penting
```

## Isi folder

| Berkas | Isi |
|---|---|
| `model.py` | DenseNet121, ResNet50 (baseline), EfficientNet-B0, Grad-CAM, dan Grad-CAM++ |
| `prepare_data.py` | Unduh, konversi DICOM, pembagian data per pasien |
| `train.py` | Pelatihan dengan loss berbobot dan early stopping (`--scratch` untuk tanpa pretrained) |
| `evaluate.py` | Recall, AUROC, pointing game, energy ratio, IoU, baseline, uji statistik, interval kepercayaan 95% |
| `figures.py` | Gambar untuk laporan |
| `app.py`, `.streamlit/` | Aplikasi Streamlit dan temanya |
| `split.csv.gz` | Pembagian latih/validasi/uji yang dipakai di laporan |
| `models/` | `app_*.pt`, ketiga model beserta ambang dan pengaturan heatmap-nya untuk aplikasi. Bobot mentah dari `train.py` juga disimpan di sini, tetapi tidak disertakan di repositori maupun zip karena besar: jalankan `train.py` dulu sebelum `evaluate.py` |
| `results/` | Angka (`metrics.json`), prediksi data uji, riwayat pelatihan, gambar |
| `results/metrics_pelatihan_ulang.json` | Hasil pelatihan ulang DenseNet121 dan ResNet50 dengan pembagian pasien lain (dibuat `prepare_data.py` tanpa `split.csv.gz` di komputer lokal; pembagiannya tidak disimpan), untuk memeriksa kestabilan |
| `samples/` | Citra contoh untuk aplikasi |

## Data dan atribusi

Data: [RSNA Pneumonia Detection Challenge 2018](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018)
(Shih dkk., *Radiology: Artificial Intelligence*, 2019, doi:10.1148/ryai.2019180041). Citranya berasal dari
[NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) (Wang dkk., CVPR 2017). Pemakaian mengikuti ketentuan RSNA:
untuk penelitian dan pendidikan, wajib mencantumkan atribusi, dan dilarang mencoba mengenali pasien.

Bobot awal: ImageNet dari torchvision.

## Asal metode

Proyek ini menggabungkan dua versi yang dikerjakan anggota tim. Grad-CAM++, energy ratio, uji statistik (McNemar dan Wilcoxon),
interval kepercayaan bootstrap, dan baseline metadata diambil dari
[RizStillLearning/pneumonia-detection](https://github.com/RizStillLearning/pneumonia-detection), lalu ditulis ulang dan
dihitung dengan data dan model di repositori ini.
