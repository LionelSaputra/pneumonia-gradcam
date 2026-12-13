"""Aplikasi Streamlit: unggah X-ray dada, lihat skor pneumonia, Grad-CAM, dan kotak radiolog untuk citra contoh.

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
LIME = (57, 255, 20)
desimal = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")


@st.cache_resource
def get_model():
    return load_model(ROOT / "models/app_model.pt")


def read_image(file, name):
    """PNG/JPG/DICOM -> citra grayscale 8-bit."""
    if not name.lower().endswith((".dcm", ".dicom")):
        return Image.open(file).convert("L")
    ds = pydicom.dcmread(file)
    px = ds.pixel_array.astype(np.float32)
    if px.ndim != 2:
        raise ValueError("DICOM harus berisi satu citra grayscale")
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":  # hitam-putih terbalik
        px = px.max() - px
    lo, hi = (0, 255) if ds.BitsStored == 8 else (px.min(), px.max())
    return Image.fromarray(((px - lo) / max(hi - lo, 1) * 255).astype(np.uint8))


def overlay(img, cam, alpha):
    cam = np.asarray(Image.fromarray(cam).resize(img.size, Image.Resampling.BILINEAR))
    heat, weight = matplotlib.colormaps["jet"](cam)[..., :3], alpha * cam[..., None]
    base = np.asarray(img, np.float32)[..., None] / 255
    return Image.fromarray(((base * (1 - weight) + heat * weight) * 255).astype(np.uint8))


def draw_boxes(img, boxes):
    img, k = img.convert("RGB"), img.width / 1024
    for x, y, w, h in boxes:
        ImageDraw.Draw(img).rectangle([x * k, y * k, (x + w) * k, (y + h) * k], outline=LIME, width=max(3, img.width // 200))
    return img


st.set_page_config(page_title="Deteksi Pneumonia + Grad-CAM", page_icon="🫁", layout="wide")
st.title("Deteksi Pneumonia dari X-Ray Dada")
st.caption("Proyek akhir COMP6826001 Deep Learning. Alat bantu belajar, **bukan** alat diagnosis medis.")

samples = json.loads((ROOT / "samples/samples.json").read_text(encoding="utf-8"))
with st.sidebar:
    st.header("Masukan")
    source = st.radio("Sumber citra", ["Contoh dari data uji", "Unggah sendiri"])
    if source == "Unggah sendiri":
        file = st.file_uploader("X-ray dada tampak depan (PNG, JPG, atau DICOM)", ["png", "jpg", "jpeg", "dcm"])
        name, boxes = (file.name if file else None), None
    else:
        s = st.selectbox("Pilih contoh", samples, format_func=lambda s: s["judul"])
        file, name, boxes = ROOT / "samples" / s["file"], s["file"], s["boxes"]
    st.header("Pengaturan")
    mode = st.radio("Ambang keputusan", ["Skrining (recall ±90%)", "Standar (0,5)"],
                    help="Mode skrining lebih jarang melewatkan pneumonia, tetapi lebih sering memberi alarm palsu.")
    alpha = st.slider("Kepekatan heatmap", 0.1, 0.9, 0.5)

if file is None:
    st.info("Unggah citra X-ray dada di panel kiri untuk memulai.")
    st.stop()
try:
    img = read_image(file, name)
except (UnidentifiedImageError, pydicom.errors.InvalidDicomError, AttributeError, ValueError, OSError) as e:
    st.error(f"Berkas tidak dapat dibaca sebagai citra X-ray: {e}")
    st.stop()
if min(img.size) < 200:
    st.error("Resolusi citra terlalu kecil (minimal 200 × 200 piksel).")
    st.stop()

model, ckpt = get_model()
x = torch.from_numpy(np.asarray(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS), np.float32) / 255)[None, None]
with torch.no_grad():
    prob = model(x).sigmoid().item()
cam = gradcam(model, x, ckpt["cam_size"])[0].numpy()
threshold = ckpt["threshold"] if mode.startswith("Skrining") else 0.5

a, b, c = st.columns([1, 1, 2])
a.metric("Skor model", desimal(prob), help="Skor 0–1 untuk membandingkan risiko, bukan probabilitas klinis.")
b.metric("Ambang", desimal(threshold))
c.metric("Hasil", "Curiga pneumonia" if prob >= threshold else "Tidak terdeteksi")
if prob >= threshold:
    st.warning("Model menandai citra ini **curiga pneumonia**. Perlu dibaca oleh dokter atau radiolog.", icon="⚠️")
else:
    st.success("Skor di bawah ambang. Hasil ini **tidak** menyingkirkan pneumonia.", icon="✅")

left, right = st.columns(2)
left.image(draw_boxes(img, boxes or []), width="stretch",
           caption="Citra asli" + (" dengan kotak radiolog (hijau)" if boxes else ""))
right.image(draw_boxes(overlay(img, cam, alpha), boxes or []), width="stretch",
            caption="Grad-CAM: makin merah, makin besar pengaruhnya pada skor")

if boxes:
    mask = box_mask(boxes)
    hit = mask[np.unravel_index(cam.argmax(), cam.shape)]
    st.markdown(f"**Kecocokan dengan radiolog:** titik terpanas berada di **{'dalam' if hit else 'luar'}** kotak, "
                f"IoU area panas (≥ {desimal(ckpt['tau'], 1)}) dengan kotak = **{desimal(iou(cam >= ckpt['tau'], mask))}**.")
elif boxes == []:
    st.markdown("Radiolog **tidak** menandai opasitas pada citra ini.")
