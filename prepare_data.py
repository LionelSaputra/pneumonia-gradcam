"""Unduh rilis resmi RSNA Pneumonia Detection Challenge 2018 lalu ubah menjadi data/images.npy + data/metadata.csv.

    python prepare_data.py            # unduh (+-4 GB) ke data/raw lalu proses
    python prepare_data.py --raw DIR  # pakai berkas yang sudah diunduh
"""
import argparse
import io
import json
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from model import SIZE

BASE = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/"
FILES = {
    "images": "pneumonia-challenge-dataset-adjudicated-kaggle_2018.zip",
    "annotations": "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json",
    "mappings": "pneumonia-challenge-dataset-mappings_2018.json",
}
DATA = Path(__file__).parent / "data"
SPLIT = Path(__file__).parent / "split.csv.gz"
SEED = 42


def load_annotations(raw):
    """Satu baris per citra: label konsensus, kotak konsensus, dan bacaan tiap radiolog."""
    doc = json.loads((raw / FILES["annotations"]).read_text(encoding="utf-8"))
    names = {l["id"]: (g["name"], l["name"].strip()) for g in doc["labelGroups"] for l in g["labels"]}
    final, boxes, readers = {}, defaultdict(list), defaultdict(lambda: defaultdict(list))
    for a in doc["datasets"][0]["annotations"]:
        uid = a.get("SOPInstanceUID")
        group, label = names[a["labelId"]]
        if uid is None:  # label tingkat studi ("Question Addressed"), bukan temuan
            continue
        box = [a["data"][k] for k in ("x", "y", "width", "height")] if a["data"] else None
        if group == "Calculated":
            final[uid] = label
            if box:
                boxes[uid].append(box)
        elif group in ("Team 1", "Team 2", "Team 2a"):
            readers[uid][a["createdById"]].append([label, box])

    rows = []
    for m in json.loads((raw / FILES["mappings"]).read_text(encoding="utf-8")):
        uid = m["SOPInstanceUID"]
        if uid in final:  # 316 citra tanpa label akhir (dikecualikan oleh RSNA) dilewati
            rows.append(dict(image_id=m["subset_img_id"], sop_uid=uid, nih_file=m["img_id"],
                             patient=m["img_id"].split("_")[0], cls=final[uid],
                             label=int(final[uid] == "Lung Opacity"), boxes=json.dumps(boxes[uid]),
                             readers=json.dumps(list(readers[uid].values()))))
    return pd.DataFrame(rows)


def split_by_patient(df):
    """70/10/20 berstrata label; seluruh citra seorang pasien berada pada satu bagian."""
    if SPLIT.exists():  # pembagian yang dipakai di laporan: hasil StratifiedGroupKFold berbeda antarversi scikit-learn
        df["split"] = df.image_id.map(pd.read_csv(SPLIT, index_col="image_id").split)
    else:
        folds = np.empty(len(df), int)
        cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        for k, (_, idx) in enumerate(cv.split(df, df.label, df.patient)):
            folds[idx] = k
        df["split"] = np.select([folds < 2, folds == 2], ["test", "val"], "train")
    assert df.split.isin(["train", "val", "test"]).all()
    assert df.groupby("patient").split.nunique().max() == 1, "pasien bocor antar-split"
    return df


def read_dicom(data):
    ds = pydicom.dcmread(io.BytesIO(data))
    px = ds.pixel_array
    assert px.dtype == np.uint8 and px.shape == (1024, 1024), (px.dtype, px.shape)
    img = Image.fromarray(px).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return ds.SOPInstanceUID, np.asarray(img), ds.PatientSex, int(ds.PatientAge), ds.ViewPosition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA / "raw")
    raw = ap.parse_args().raw
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        if not (raw / name).exists():
            print("mengunduh", name, flush=True)
            urllib.request.urlretrieve(BASE + name, raw / (name + ".part"))
            (raw / (name + ".part")).rename(raw / name)

    df = split_by_patient(load_annotations(raw))
    row = {uid: i for i, uid in enumerate(df.sop_uid)}
    images = np.lib.format.open_memmap(DATA / "images.npy", "w+", np.uint8, (len(df), SIZE, SIZE))
    meta = [None] * len(df)
    with zipfile.ZipFile(raw / FILES["images"]) as z, ProcessPoolExecutor() as pool:
        names = [n for n in z.namelist() if n.lower().endswith(".dcm")]
        for s in range(0, len(names), 512):  # baca per blok agar RAM tetap kecil
            for uid, img, sex, age, view in pool.map(read_dicom, [z.read(n) for n in names[s:s + 512]], chunksize=16):
                if uid in row:
                    images[row[uid]] = img
                    meta[row[uid]] = (sex, age, view)
            print(f"{min(s + 512, len(names))}/{len(names)} DICOM", flush=True)
    assert all(meta), f"{meta.count(None)} citra berlabel tidak ada di zip"
    images.flush()
    df[["sex", "age", "view"]] = meta
    df.to_csv(DATA / "metadata.csv", index=False)
    print(df.groupby("split").agg(citra=("label", "size"), pasien=("patient", "nunique"), positif=("label", "mean")))


if __name__ == "__main__":
    main()
