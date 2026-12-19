"""Aplikasi Streamlit: unggah X-ray dada, lihat skor pneumonia, heatmap Grad-CAM / Grad-CAM++, dan kotak radiolog.

    streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pydicom
import streamlit as st
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError

from evaluate import box_mask, iou
from model import SIZE, gradcam, load_model

ROOT = Path(__file__).parent
BOX = (64, 255, 120)
NAME = {"densenet121": "DenseNet121", "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0"}
AMBER, GREEN = "#B7701A", "#2F7D5B"
desimal = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
persen = lambda v: f"{100 * v:.0f}%"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
body, p, li, label, input, textarea, h1, h2, h3, h4, [data-testid="stMarkdownContainer"], [data-testid="stMetricValue"],
[data-testid="stWidgetLabel"], [data-baseweb="tab"], [data-baseweb="select"] div { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }
h1 { font-weight: 600; letter-spacing: -0.01em; font-size: 2rem !important; }
.subjudul { color: #5B6B78; margin: -0.6rem 0 1.6rem; max-width: 68ch; }
.vonis { display: flex; gap: 2.5rem; align-items: flex-end; flex-wrap: wrap; margin: 0.4rem 0 1.4rem; }
.vonis .status { font-size: 1.75rem; font-weight: 600; line-height: 1.15; }
.vonis .catatan { color: #5B6B78; margin-top: 0.35rem; max-width: 46ch; }
.skala { flex: 1; min-width: 280px; }
.skala .angka { display: flex; justify-content: space-between; color: #5B6B78; font-size: 0.85rem; }
.skala .angka b { color: #1D2B36; font-size: 1.05rem; }
.jalur { position: relative; height: 12px; background: #DCE3E8; border-radius: 6px; margin: 0.45rem 0 1.6rem; }
.jalur .isi { height: 12px; border-radius: 6px; }
.jalur .tanda { position: absolute; top: -6px; width: 2px; height: 24px; background: #1D2B36; }
.jalur .label { position: absolute; top: 20px; transform: translateX(-50%); font-size: 0.8rem; color: #1D2B36; white-space: nowrap; }
.st-key-lightbox { background: #10171D; border-radius: 10px; padding: 1.1rem 1.1rem 0.6rem; }
.st-key-lightbox [data-testid="stImageCaption"], .st-key-lightbox p { color: #B8C4CC !important; }
.cocok { border-top: 1px solid #DCE3E8; padding-top: 0.9rem; margin-top: 1rem; color: #1D2B36; }
</style>
"""


@st.cache_resource
def get_model(arch):
    return load_model(ROOT / f"models/app_{arch}.pt")


@st.cache_data
def get_summary():
    return json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))


def read_image(file, name):
    """PNG/JPG/DICOM -> citra grayscale 8-bit."""
    if not name.lower().endswith((".dcm", ".dicom")):
        img = Image.open(file)
        if img.mode.startswith(("I", "F")):  # PNG 16-bit: skalakan ke 0-255, convert("L") akan memotong nilai > 255
            a = np.asarray(img, np.float32)
            img = Image.fromarray(((a - a.min()) / max(float(np.ptp(a)), 1) * 255).astype(np.uint8))
        return img.convert("L")
    ds = pydicom.dcmread(file)
    px = ds.pixel_array.astype(np.float32)
    if px.ndim != 2:
        raise ValueError("DICOM harus berisi satu citra grayscale")
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":  # hitam-putih terbalik
        px = px.max() - px
    lo, hi = (0, 255) if ds.BitsStored == 8 else (px.min(), px.max())
    return Image.fromarray(((px - lo) / max(hi - lo, 1) * 255).astype(np.uint8))


@st.cache_data(max_entries=16, show_spinner="Menganalisis citra...")
def analyse(pixels, arch, plus):
    """Skor model dari citra 320 px dan heatmap dari citra yang diperbesar ke ukuran pilihan validasi."""
    model, ckpt = get_model(arch)
    x = torch.from_numpy(pixels.astype(np.float32) / 255)[None, None]
    with torch.no_grad():
        prob = model(x).sigmoid().item()
    return prob, gradcam(model, x, ckpt["cam_size"], plus)[0].numpy()


def overlay(img, cam, alpha):
    cam = np.asarray(Image.fromarray(cam).resize(img.size, Image.Resampling.BILINEAR))
    heat, weight = matplotlib.colormaps["jet"](cam)[..., :3], alpha * cam[..., None]
    base = np.asarray(img, np.float32)[..., None] / 255
    return Image.fromarray(((base * (1 - weight) + heat * weight) * 255).astype(np.uint8))


def draw_boxes(img, boxes):
    img, k = img.convert("RGB"), img.width / 1024
    for x, y, w, h in boxes:
        ImageDraw.Draw(img).rectangle([x * k, y * k, (x + w) * k, (y + h) * k], outline=BOX, width=max(3, img.width // 200))
    return img


def verdict(prob, threshold):
    positive = prob >= threshold
    color = AMBER if positive else GREEN
    status = "Curiga pneumonia" if positive else "Di bawah ambang"
    note = ("Perlu dibaca dokter atau radiolog. Banyak citra yang ditandai ternyata kelainan lain."
            if positive else "Skor lebih rendah dari ambang. Hasil ini tidak menjamin paru bebas pneumonia.")
    st.html(f"""
    <div class="vonis">
      <div><div class="status" style="color:{color}">{status}</div><div class="catatan">{note}</div></div>
      <div class="skala">
        <div class="angka"><span>Skor model <b>{desimal(prob)}</b></span><span>0 sampai 1</span></div>
        <div class="jalur" role="img" aria-label="Skor {desimal(prob)}, ambang {desimal(threshold)}">
          <div class="isi" style="width:{prob:.1%}; background:{color}"></div>
          <div class="tanda" style="left:{threshold:.1%}"></div>
          <div class="label" style="left:{threshold:.1%}">ambang {desimal(threshold)}</div>
        </div>
      </div>
    </div>""")


st.set_page_config(page_title="Deteksi Pneumonia dari X-Ray Dada", page_icon="🫁", layout="wide")
st.html(CSS)
metrics = get_summary()
runs = {r["arch"]: r for r in metrics["runs"]}
label = lambda a: NAME[a] + (" (utama)" if a == metrics["utama"] else " (baseline)" if a == metrics.get("baseline") else "")
samples = json.loads((ROOT / "samples/samples.json").read_text(encoding="utf-8"))

with st.sidebar:
    st.subheader("Citra")
    source = st.radio("Sumber", ["Contoh dari data uji", "Unggah sendiri"], label_visibility="collapsed")
    if source == "Unggah sendiri":
        file = st.file_uploader("X-ray dada tampak depan", ["png", "jpg", "jpeg", "dcm"], help="PNG, JPG, atau DICOM. Berkas tidak disimpan.")
        name, boxes = (file.name if file else None), None
    else:
        s = st.selectbox("Contoh", samples, format_func=lambda s: s["judul"])
        file, name, boxes = ROOT / "samples" / s["file"], s["file"], s["boxes"]
    st.subheader("Pengaturan")
    arch = st.selectbox("Model", [metrics["utama"]] + [a for a in runs if a != metrics["utama"]], format_func=label,
                        help="Model utama dipilih dari data validasi. Dua model lain bisa dipakai sebagai pembanding.")
    mode = st.radio("Ambang keputusan", ["Skrining", "Standar (0,5)"],
                    help="Skrining memakai ambang yang menemukan ±90% kasus pada data validasi. Kasus terlewat lebih sedikit, alarm palsu lebih banyak.")
    method = st.segmented_control("Metode heatmap", ["Grad-CAM", "Grad-CAM++"], default="Grad-CAM", required=True)
    alpha = st.select_slider("Kepekatan heatmap", [round(0.1 * i, 1) for i in range(1, 10)], 0.5, format_func=lambda v: desimal(v, 1))
    st.caption("Alat bantu belajar, bukan alat diagnosis.")

_, ckpt = get_model(arch)
run = runs[arch]
st.title("Deteksi Pneumonia dari X‑Ray Dada")
st.html(f'<p class="subjudul">Model {NAME[ckpt["arch"]]} memberi skor kecurigaan pneumonia, lalu heatmap menunjukkan bagian gambar '
        'yang paling memengaruhi skor itu. Untuk citra contoh, kotak hijau adalah area yang ditandai radiolog.</p>')

if file is None:
    st.info("Unggah X-ray dada tampak depan (PNG, JPG, atau DICOM) di panel kiri, atau kembali ke citra contoh.")
    st.stop()
try:
    img = read_image(file, name)
except (UnidentifiedImageError, Image.DecompressionBombError, pydicom.errors.InvalidDicomError, AttributeError, ValueError, OSError, RuntimeError) as e:
    st.error(f"Berkas tidak dapat dibaca sebagai citra X-ray ({e}). Simpan ulang sebagai PNG atau JPG, lalu unggah lagi.")
    st.stop()
if min(img.size) < 200:
    st.error("Resolusi citra terlalu kecil. Unggah citra minimal 200 × 200 piksel.")
    st.stop()

plus = method == "Grad-CAM++"
prob, cam = analyse(np.asarray(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)), arch, plus)
threshold = ckpt["threshold"] if mode == "Skrining" else 0.5
verdict(prob, threshold)

with st.container(key="lightbox"):
    left, right = st.columns(2, gap="medium")
    left.image(draw_boxes(img, boxes or []), width="stretch", caption="X-ray asli" + (" dan kotak radiolog" if boxes else ""))
    right.image(draw_boxes(overlay(img, cam, alpha), boxes or []), width="stretch",
                caption=f"{method}: makin merah, makin besar pengaruhnya pada skor")

if boxes:
    mask, tau = box_mask(boxes), ckpt["tau_pp" if plus else "tau"]
    hit = mask[np.unravel_index(cam.argmax(), cam.shape)]
    st.html(f'<div class="cocok"><b>Dibandingkan dengan radiolog:</b> titik terpanas heatmap berada di '
            f'<b>{"dalam" if hit else "luar"}</b> kotak. IoU area panas (nilai ≥ {desimal(tau, 1)}) dengan kotak: '
            f'<b>{desimal(iou(cam >= tau, mask))}</b>.</div>')
elif boxes == []:
    st.html('<div class="cocok">Radiolog <b>tidak</b> menandai area pneumonia pada citra ini.</div>')

st.write("")
how, perf, limits = st.tabs(["Cara kerja", "Kinerja model", "Batasan"])
with how:
    st.markdown(f"""
1. Berkas dibaca sebagai citra abu-abu. DICOM dengan warna terbalik (MONOCHROME1) dibalik dulu.
2. Citra diubah menjadi {SIZE}×{SIZE} piksel dan dinormalisasi seperti saat pelatihan.
3. {NAME[ckpt['arch']]} menghasilkan skor 0 sampai 1. Skor ini untuk mengurutkan risiko, bukan peluang sakit.
4. Skor dibandingkan dengan ambang. Ambang skrining ({desimal(run['at_recall']['threshold'])}) dipilih pada data validasi untuk model ini.
5. Heatmap dihitung dari lapisan konvolusi terakhir, dengan citra diperbesar ke {ckpt['cam_size']} piksel agar lebih halus.
""")
with perf:
    ci, c = metrics["ci"], run["at_recall"]
    auroc_ci = ci.get("auroc_" + arch)
    a, b, d, e = st.columns(4)
    a.metric("AUROC", desimal(run["auroc"], 3), help=f"Interval kepercayaan 95%: {desimal(auroc_ci[0], 3)}–{desimal(auroc_ci[1], 3)}" if auroc_ci else None)
    b.metric("Recall (skrining)", persen(c["recall"]), help=f"Precision {persen(c['precision'])}, akurasi {persen(c['accuracy'])} pada ambang skrining.")
    d.metric("Heatmap tepat di kotak", f"{persen(run['hit'])} / {persen(run['plus']['hit'])}",
             help="Grad-CAM / Grad-CAM++, pada X-ray uji positif. Tebakan posisi rata-rata: " + persen(metrics["prior"]["hit"]))
    e.metric("Parameter", f"{desimal(run['param_juta'], 1)} juta")
    n_test = sum(int(v) for v in metrics["data"]["test"].values())
    st.caption(f"Dihitung pada {n_test:,} X-ray uji dari pasien yang tidak dipakai saat pelatihan.".replace(",", "."))
with limits:
    st.markdown("""
- Model dilatih dengan data dari satu rumah sakit di Amerika Serikat. Hasil di rumah sakit lain bisa lebih buruk.
- Kelainan paru selain pneumonia sering ikut ditandai, karena sama-sama tampak putih pada X-ray.
- Heatmap menunjukkan area yang memengaruhi skor, bukan batas pasti kelainan. Pada kelainan kecil, heatmap sering meleset.
- Aplikasi tidak memeriksa apakah gambar benar-benar X-ray dada.
""")
