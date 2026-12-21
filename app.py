"""Aplikasi Streamlit: skor pneumonia dan heatmap Grad-CAM / Grad-CAM++ dari X-ray dada, perbandingan tiga model,
kinerja pada data uji dengan ambang yang bisa digeser, dan penjelasan proyek.

    streamlit run app.py
"""
import io
import json
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import pydicom
import streamlit as st
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError

from evaluate import box_mask, classification, iou
from model import SIZE, gradcam, load_model

ROOT = Path(__file__).parent
BOX = (64, 255, 120)
NAME = {"densenet121": "DenseNet121", "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0"}
AMBER, HIJAU = ("#8A4F0C", "#FBEBD6", "#C77A1B"), ("#256B4C", "#E1F0E8", "#2F7D5B")  # teks, latar, batang
desimal = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
persen = lambda v, n=0: f"{100 * v:.{n}f}%".replace(".", ",")
ribuan = lambda v: f"{v:,}".replace(",", ".")
REPO = "https://github.com/LionelSaputra/pneumonia-gradcam"
KOMA = "replace(datum.label, '.', ',')"  # angka sumbu grafik memakai koma desimal

CSS = """
<style>
.block-container { max-width: 1200px; padding-top: 5rem; }
h1 { font-weight: 800 !important; letter-spacing: -0.025em; font-size: 2.5rem !important; line-height: 1.1 !important; color: #1D2B36 !important; }
.subjudul { color: #5B6B78; margin: -0.4rem 0 1.4rem; max-width: 70ch; }
.vonis { display: flex; gap: 1.5rem 3rem; align-items: center; flex-wrap: wrap; border-radius: 16px; padding: 1.4rem 1.7rem; margin-bottom: 0.5rem; }
.vonis .skor { font-size: 4rem; font-weight: 800; line-height: 1; letter-spacing: -0.04em; font-variant-numeric: tabular-nums; }
.vonis .teks { flex: 1 1 260px; }
.vonis .status { font-size: 1.5rem; font-weight: 700; line-height: 1.2; }
.vonis .catatan { color: #45545F; margin-top: 0.3rem; max-width: 46ch; }
.vonis .skala { flex: 1 1 300px; padding-bottom: 1.3rem; }
.vonis .ujung { display: flex; justify-content: space-between; color: #45545F; font-size: 0.85rem; }
.jalur { position: relative; height: 14px; background: #FFFFFF; border-radius: 7px; margin-top: 0.4rem; }
.jalur .isi { height: 14px; border-radius: 7px; }
.jalur .tanda { position: absolute; top: -5px; width: 3px; height: 24px; background: #1D2B36; border-radius: 2px; }
.jalur .label { position: absolute; top: 22px; transform: translateX(-50%); font-size: 0.85rem; font-weight: 600; color: #1D2B36; white-space: nowrap; }
.st-key-lightbox { background: #10171D; border-radius: 16px; padding: 1.2rem 1.2rem 0.7rem; }
.st-key-lightbox * { color: #C9D3DA !important; opacity: 1 !important; }
.cocok { background: #EAF0F3; border-radius: 12px; padding: 0.9rem 1.2rem; margin-top: 0.4rem; color: #1D2B36; }
.kartu { border-radius: 14px; padding: 1.1rem 1.25rem; height: 100%; background: #EAF0F3; }
.kartu .besar { font-size: 2.3rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
.kartu .kecil { color: #45545F; margin-top: 0.25rem; }
.kartu h4 { margin: 0 0 0.3rem; font-size: 1.05rem; font-weight: 700; color: #1D2B36; }
.matriks { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
.langkah { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.8rem; margin: 0.4rem 0 1.4rem; }
[data-testid="stMetric"] { background: #EAF0F3; border-radius: 12px; padding: 0.9rem 1.1rem; }
[data-testid="stMetricValue"] { font-weight: 700; color: #1D2B36; }
</style>
"""


@st.cache_resource
def get_model(arch):
    return load_model(ROOT / f"models/app_{arch}.pt")


@st.cache_data
def get_predictions():
    return pd.read_csv(ROOT / "results/test_predictions.csv")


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


@st.cache_data(max_entries=16, show_spinner="Sedang membaca X-ray...")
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
    teks, latar, batang = AMBER if positive else HIJAU
    status = "Curiga pneumonia" if positive else "Tidak dicurigai pneumonia"
    note = ("Sebaiknya dibaca dokter atau radiolog. Tanda ini belum pasti pneumonia, karena kelainan paru lain sering ikut tertandai."
            if positive else "Model tidak menemukan tanda pneumonia yang cukup kuat. Ini bukan jaminan paru-parunya sehat.")
    st.html(f"""
    <div class="vonis" style="background:{latar}">
      <div class="skor" style="color:{teks}">{desimal(prob)}</div>
      <div class="teks"><div class="status" style="color:{teks}">{status}</div><div class="catatan">{note}</div></div>
      <div class="skala">
        <div class="ujung"><span>Skor 0</span><span>1</span></div>
        <div class="jalur" role="img" aria-label="Skor {desimal(prob)}, ambang {desimal(threshold)}">
          <div class="isi" style="width:{prob:.1%}; background:{batang}"></div>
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
    st.subheader("Pilih X-ray")
    source = st.radio("Sumber", ["Pakai contoh", "Unggah sendiri"], label_visibility="collapsed")
    if source == "Unggah sendiri":
        file = st.file_uploader("X-ray dada tampak depan", ["png", "jpg", "jpeg", "dcm"], help="Bisa PNG, JPG, atau DICOM. File kamu tidak disimpan.")
        name, boxes = (file.name if file else None), None
    else:
        s = st.selectbox("Contoh", samples, format_func=lambda s: s["judul"])
        file, name, boxes = ROOT / "samples" / s["file"], s["file"], s["boxes"]
    st.subheader("Pengaturan")
    arch = st.selectbox("Model", [metrics["utama"]] + [a for a in runs if a != metrics["utama"]], format_func=label,
                        help="EfficientNet-B0 adalah model utama kami. Dua lainnya untuk perbandingan.")
    mode = st.radio("Ambang keputusan", ["Skrining", "Standar (0,5)"],
                    help="Mode skrining lebih peka: sekitar 9 dari 10 kasus pneumonia tertangkap, tapi alarm palsunya lebih banyak.")
    method = st.segmented_control("Metode heatmap", ["Grad-CAM", "Grad-CAM++"], default="Grad-CAM", required=True)
    alpha = st.select_slider("Kepekatan heatmap", [round(0.1 * i, 1) for i in range(1, 10)], 0.5, format_func=lambda v: desimal(v, 1))
    st.caption("Dibuat untuk belajar, bukan untuk diagnosis.")

_, ckpt = get_model(arch)
run, plus = runs[arch], method == "Grad-CAM++"


def load_input():
    """Gambar yang dipilih di panel kiri; halaman berhenti dengan pesan bila belum ada atau tidak terbaca."""
    if file is None:
        st.info("Unggah X-ray dada tampak depan (PNG, JPG, atau DICOM) di panel kiri. Belum punya? Pakai contoh yang tersedia.")
        st.stop()
    try:
        img = read_image(file, name)
    except (UnidentifiedImageError, Image.DecompressionBombError, pydicom.errors.InvalidDicomError, AttributeError, ValueError, OSError, RuntimeError) as e:
        st.error(f"File ini tidak bisa dibaca sebagai gambar ({e}). Coba simpan ulang sebagai PNG atau JPG, lalu unggah lagi.")
        st.stop()
    if min(img.size) < 200:
        st.error("Gambarnya terlalu kecil. Pakai gambar minimal 200 × 200 piksel.")
        st.stop()
    return img, np.asarray(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def limit_of(a):
    return get_model(a)[1]["threshold"] if mode == "Skrining" else 0.5


def card(big, small, colors=HIJAU):
    return f'<div class="kartu" style="background:{colors[1]}"><div class="besar" style="color:{colors[0]}">{big}</div><div class="kecil">{small}</div></div>'


def page_check():
    st.title("Apakah X‑ray ini menunjukkan pneumonia?")
    st.html(f'<p class="subjudul">{NAME[arch]} memberi skor dari 0 sampai 1, lalu heatmap menunjukkan bagian mana yang '
            'membuatnya curiga. Pada X-ray contoh, kotak hijau adalah area yang ditandai radiolog.</p>')
    img, pixels = load_input()
    prob, cam = analyse(pixels, arch, plus)
    verdict(prob, limit_of(arch))
    result = draw_boxes(overlay(img, cam, alpha), boxes or [])
    with st.container(key="lightbox"):
        left, right = st.columns(2, gap="medium")
        left.image(draw_boxes(img, boxes or []), width="stretch", caption="X-ray asli" + (" dengan kotak radiolog" if boxes else ""))
        right.image(result, width="stretch", caption=f"{method}: makin merah, makin berpengaruh")
    if boxes:
        mask, tau = box_mask(boxes), ckpt["tau_pp" if plus else "tau"]
        hit = mask[np.unravel_index(cam.argmax(), cam.shape)]
        st.html(f'<div class="cocok"><b>{"Cocok dengan radiolog." if hit else "Beda dengan radiolog."}</b> Titik terpanas heatmap ada di '
                f'<b>{"dalam" if hit else "luar"}</b> kotak. Tumpang tindih area panas dengan kotak (IoU): '
                f'<b>{desimal(iou(cam >= tau, mask))}</b> dari 1.</div>')
    elif boxes == []:
        st.html('<div class="cocok">Radiolog <b>tidak</b> menandai pneumonia pada X-ray ini.</div>')
    buf = io.BytesIO()
    result.save(buf, "PNG")
    st.download_button("Unduh gambar heatmap", buf.getvalue(), f"heatmap_{Path(name).stem}_{arch}.png", "image/png", icon=":material/download:")
    with st.expander("Gimana cara kerjanya?"):
        st.markdown(f"""
1. X-ray diubah jadi gambar abu-abu berukuran {SIZE}×{SIZE} piksel, sama seperti saat model dilatih.
2. {NAME[arch]} memberi skor 0 sampai 1. Makin tinggi, makin curiga. Skor 0,8 bukan berarti peluang sakitnya 80%.
3. Kalau skornya melewati ambang, X-ray ditandai. Ambang skrining model ini {desimal(run['at_recall']['threshold'])}, dipilih dari data validasi.
4. Untuk heatmap, X-ray diperbesar dulu ke {ckpt['cam_size']} piksel supaya hasilnya lebih halus, lalu dihitung area mana yang paling menaikkan skor.
""")


def page_compare():
    st.title("Satu X-ray, tiga pendapat")
    st.html('<p class="subjudul">Ketiga model membaca X-ray yang sama. Lihat apakah mereka sepakat dan menunjuk tempat yang sama. '
            'Tiap model punya ambang sendiri, jadi jangan bandingkan angka skornya langsung.</p>')
    img, pixels = load_input()
    out = {a: analyse(pixels, a, plus) for a in runs}
    votes = sum(p >= limit_of(a) for a, (p, _) in out.items())
    st.html('<div class="cocok" style="margin-bottom:0.6rem">' + {
        3: "Ketiga model sepakat: <b>curiga pneumonia</b>.", 0: "Ketiga model sepakat: <b>tidak dicurigai</b>.",
    }.get(votes, f"Mereka <b>tidak sepakat</b>: {votes} dari 3 model curiga pneumonia.") + "</div>")
    mask = box_mask(boxes) if boxes else None
    for col, (a, (p, cam)) in zip(st.columns(3, gap="medium"), out.items()):
        positive = p >= limit_of(a)
        note = f"<b>{'Curiga pneumonia' if positive else 'Tidak dicurigai'}</b><br>Ambang {desimal(limit_of(a))}"
        if mask is not None:
            note += f"<br>Titik terpanas di {'dalam' if mask[np.unravel_index(cam.argmax(), cam.shape)] else 'luar'} kotak"
        with col:
            st.markdown(f"**{label(a)}**")
            st.html(card(desimal(p), note, AMBER if positive else HIJAU))
            st.image(draw_boxes(overlay(img, cam, alpha), boxes or []), width="stretch", caption=method)


def page_performance():
    t = get_predictions()
    y, p = t.label.to_numpy(), t["prob_" + arch].to_numpy()
    st.title(f"Seberapa bagus {NAME[arch]}?")
    st.html(f'<p class="subjudul">Diuji dengan {ribuan(len(t))} X-ray dari pasien yang belum pernah dilihat model. '
            'Ganti model di panel kiri untuk melihat angka model lain.</p>')
    ci = metrics["ci"]["auroc_" + arch]
    a, b, c, d = st.columns(4)
    a.metric("AUROC", desimal(run["auroc"], 3), help=f"Interval kepercayaan 95%: {desimal(ci[0], 3)}–{desimal(ci[1], 3)}")
    b.metric("AUPRC", desimal(run["auprc"], 3), help=f"Tebakan acak hanya {desimal(y.mean(), 3)}.")
    c.metric(f"{method} tepat", persen((run["plus"] if plus else run)["hit"]),
             help=f"Titik terpanas ada di dalam kotak radiolog, pada X-ray uji positif. Grad-CAM {persen(run['hit'])}, Grad-CAM++ {persen(run['plus']['hit'])}, tebakan posisi rata-rata {persen(metrics['prior']['hit'])}.")
    d.metric("Parameter", f"{desimal(run['param_juta'], 1)} juta")

    st.subheader("Coba geser ambangnya")
    start = round(run["at_recall"]["threshold"], 2)
    cut = st.select_slider("Ambang keputusan", [i / 100 for i in range(1, 100)], start, key="ambang_" + arch, format_func=desimal,
                           help="Ini hanya untuk melihat efeknya. Ambang yang dipakai aplikasi tetap dari data validasi.")
    r = classification(y, p, run["at_recall"]["threshold"] if cut == start else cut)
    left, right = st.columns([3, 2], gap="large")
    with left:
        bins = np.linspace(0, 1, 41)
        hist = pd.DataFrame([dict(x=lo, x2=hi, porsi=100 * k / m.sum(), kelas=n) for n, m in (("Pneumonia", y == 1), ("Bukan pneumonia", y == 0))
                             for lo, hi, k in zip(bins, bins[1:], np.histogram(p[m], bins)[0])])
        bars = alt.Chart(hist).mark_bar(opacity=0.75).encode(
            alt.X("x:Q", title="Skor model", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(labelExpr=KOMA, grid=False)), x2="x2:Q",
            y=alt.Y("porsi:Q", stack=None, title="% X-ray dalam kelasnya", axis=alt.Axis(labelExpr=KOMA)), y2=alt.value(alt.expr("height")),
            color=alt.Color("kelas:N", title=None, legend=alt.Legend(orient="top"), scale=alt.Scale(domain=["Pneumonia", "Bukan pneumonia"], range=["#C77A1B", "#9DB4C6"])),
            tooltip=[alt.Tooltip("kelas:N", title="Kelas"), alt.Tooltip("porsi:Q", title="% dalam kelasnya", format=".1f")])
        rule = alt.Chart(pd.DataFrame(dict(x=[cut]))).mark_rule(color="#1D2B36", strokeWidth=3).encode(x="x:Q")
        st.altair_chart((bars + rule).properties(height=330), width="stretch")
        st.caption("Garis hitam adalah ambang. Semua X-ray di sebelah kanannya ditandai curiga. Geser ke kiri: lebih sedikit yang terlewat, tapi alarm palsu bertambah.")
    with right:
        st.html('<div class="matriks">' + card(ribuan(r["tp"]), "pneumonia ditemukan") + card(ribuan(r["fn"]), "pneumonia terlewat", AMBER)
                + card(ribuan(r["tn"]), "benar tidak ditandai") + card(ribuan(r["fp"]), "alarm palsu", AMBER) + "</div>")
        st.html(f'<div class="cocok">Recall <b>{persen(r["recall"], 1)}</b>, precision <b>{persen(r["precision"], 1)}</b>, '
                f'spesifisitas <b>{persen(r["specificity"], 1)}</b>, akurasi <b>{persen(r["accuracy"], 1)}</b>.</div>')

    st.subheader("Dibanding dua model lain")
    st.dataframe(pd.DataFrame([{
        "Model": label(k), "AUROC": desimal(v["auroc"], 3), "Recall": persen(v["at_recall"]["recall"], 1), "Precision": persen(v["at_recall"]["precision"], 1),
        "Grad-CAM tepat": persen(v["hit"]), "Grad-CAM++ tepat": persen(v["plus"]["hit"]),
        "IoU": f"{desimal(v['iou'])} / {desimal(v['plus']['iou'])}", "Parameter": f"{desimal(v['param_juta'], 1)} juta"} for k, v in runs.items()]),
        hide_index=True, width="stretch")
    st.caption("Recall dan precision dihitung dengan ambang skrining tiap model. IoU ditulis Grad-CAM / Grad-CAM++. "
               "Kemampuan mengenali pneumonianya mirip, yang beda jauh adalah ketepatan heatmap-nya.")
    guess = metrics["prior"]["hit"]
    hits = pd.DataFrame([dict(nama=NAME[k], metode=n, nilai=100 * w["hit"]) for k, v in runs.items() for n, w in (("Grad-CAM", v), ("Grad-CAM++", v["plus"]))])
    base = alt.Chart(hits).encode(alt.Y("nama:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)), alt.YOffset("metode:N"),
                                  alt.X("nilai:Q", title="Titik terpanas di dalam kotak radiolog (%)", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(grid=False, tickCount=5)))
    rule = alt.Chart(pd.DataFrame(dict(x=[100 * guess]))).mark_rule(color="#1D2B36", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q")
    st.altair_chart((base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color("metode:N", title=None, legend=alt.Legend(orient="top", columnPadding=24), scale=alt.Scale(domain=["Grad-CAM", "Grad-CAM++"], range=["#1F4E79", "#9DB4C6"])))
                     + base.mark_text(align="left", dx=6, fontWeight="bold", color="#1D2B36").encode(text=alt.Text("nilai:Q", format=".0f")) + rule).properties(height=270), width="stretch")
    st.caption(f"Garis putus-putus: hasil kalau cuma menebak posisi yang paling sering sakit ({persen(guess)}).")


def page_about():
    st.title("Tentang proyek")
    st.html('<p class="subjudul">Proyek akhir COMP6826001 Deep Learning, BINUS University. Kami ingin tahu dua hal: seberapa jago CNN mengenali pneumonia, '
            'dan apakah ia melihat ke tempat yang sama dengan radiolog.</p>')
    data = metrics["data"]
    steps = [("Dataset", f"{ribuan(sum(sum(v.values()) for v in data.values()))} X-ray dari {ribuan(sum(metrics['pasien'].values()))} pasien, RSNA Pneumonia Detection Challenge 2018."),
             ("Pembagian data", "Dibagi 70/10/20% per pasien, supaya foto orang yang sama tidak muncul di data latih dan data uji."),
             ("Pelatihan", "Tiga CNN pretrained ImageNet di-fine-tune. Kasus pneumonia diberi bobot lebih karena jumlahnya sedikit."),
             ("Validasi", "Di sini kami memilih model utama, ambang skrining, dan ukuran heatmap."),
             ("Pengujian", "Model diuji sekali di akhir, lalu heatmap-nya dicocokkan dengan kotak radiolog.")]
    st.html('<div class="langkah">' + "".join(f'<div class="kartu"><h4>{i}. {h}</h4><div class="kecil">{b}</div></div>' for i, (h, b) in enumerate(steps, 1)) + "</div>")
    st.image(ROOT / "results/figures/dataset.png", width="stretch", caption="Contoh dari tiap kelas. Kotak hijau digambar oleh radiolog.")
    left, right = st.columns(2, gap="large")
    left.subheader("Yang perlu diingat")
    left.markdown("""
- Datanya dari satu rumah sakit di Amerika Serikat, jadi hasilnya bisa berbeda di rumah sakit lain.
- Kelainan paru lain sering ikut tertandai karena sama-sama tampak putih di X-ray.
- Heatmap bukan garis batas penyakit. Kalau kelainannya kecil, heatmap sering meleset.
- Aplikasi tidak bisa mengecek apakah gambar yang kamu unggah memang X-ray dada.
""")
    right.subheader("Sumber")
    right.markdown(f"""
- Data: RSNA Pneumonia Detection Challenge 2018 (Shih dkk., 2019), citra dari NIH Clinical Center (Wang dkk., 2017).
- Bobot awal: ImageNet dari torchvision.
- Kode, semua angka, dan cara mengulang eksperimennya: [GitHub]({REPO}).
""")


st.navigation([st.Page(page_check, title="Periksa X-ray", icon=":material/radiology:", url_path="periksa", default=True),
               st.Page(page_compare, title="Bandingkan model", icon=":material/compare:", url_path="bandingkan"),
               st.Page(page_performance, title="Kinerja", icon=":material/monitoring:", url_path="kinerja"),
               st.Page(page_about, title="Tentang", icon=":material/info:", url_path="tentang")], position="top").run()
