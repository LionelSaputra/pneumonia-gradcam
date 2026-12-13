# Klasifikasi Pneumonia dari X-Ray Dada + Evaluasi Grad-CAM

Proyek akhir COMP6826001 Deep Learning. DenseNet121 dan ResNet50 mendeteksi opasitas yang mencurigakan pneumonia,
lalu heatmap Grad-CAM-nya dinilai terhadap kotak yang digambar radiolog.

> Untuk pembelajaran saja, bukan alat diagnosis.

## Menjalankan aplikasi

Butuh Python 3.10–3.13. Dari folder ini:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Model (`models/app_model.pt`) dan 8 citra contoh sudah disertakan, jadi tidak perlu mengunduh dataset atau punya GPU.

## Mengulang eksperimen

**Di Google Colab (disarankan):** unggah `pneumonia_gradcam_colab.ipynb`, pilih runtime GPU, lalu Runtime → Run all.
Agar pembagian datanya persis sama dengan laporan, unggah juga `split.csv.gz` ke panel Files sebelum menjalankan.

**Di komputer sendiri** (butuh GPU dan ±10 GB ruang kosong):

```powershell
python prepare_data.py          # unduh data resmi RSNA (±4 GB), bagi per pasien
python train.py densenet121
python train.py resnet50
python evaluate.py              # results/metrics.json, results/test_predictions.csv, models/app_model.pt
python figures.py               # results/figures/*.png (jalankan setelah evaluate.py)
python test_project.py          # uji cepat fungsi penting
```

## Isi folder

| Berkas | Isi |
|---|---|
| `model.py` | Arsitektur dan Grad-CAM |
| `prepare_data.py` | Unduh, konversi DICOM, pembagian data per pasien |
| `train.py` | Pelatihan dengan loss berbobot dan early stopping |
| `evaluate.py` | Recall, AUROC, pointing game, IoU, pembanding |
| `figures.py` | Gambar untuk laporan |
| `app.py` | Aplikasi Streamlit |
| `split.csv.gz` | Pembagian latih/validasi/uji yang dipakai di laporan |
| `models/` | `app_model.pt`, model utama untuk aplikasi. `train.py` juga menyimpan bobot kedua model di sini (tidak disertakan di zip karena besar) |
| `results/` | Angka (`metrics.json`), prediksi data uji, riwayat pelatihan, gambar |
| `results/metrics_pelatihan_ulang.json` | Hasil pelatihan ulang dengan pembagian pasien lain, untuk memeriksa kestabilan |
| `samples/` | Citra contoh untuk aplikasi |

## Data dan atribusi

Data: [RSNA Pneumonia Detection Challenge 2018](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018)
(Shih dkk., *Radiology: Artificial Intelligence*, 2019, doi:10.1148/ryai.2019180041). Citranya berasal dari
[NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) (Wang dkk., CVPR 2017). Pemakaian mengikuti ketentuan RSNA:
untuk penelitian dan pendidikan, wajib mencantumkan atribusi, dan dilarang mencoba mengenali pasien.

Bobot awal: ImageNet dari torchvision.
