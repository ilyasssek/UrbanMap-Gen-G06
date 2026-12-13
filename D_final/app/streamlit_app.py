"""UrbanMap Gen — Streamlit application.

Run:  streamlit run app/streamlit_app.py
Models are read from app/models_registry.json (keeps the legacy A / B / C / B_V2 / V7 / V8 / V9 checkpoints
next to the new ones) and from every *.pt file found in checkpoints/.
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from urbanmap.classical import ClassicalParams, classical_roads  # noqa: E402
from urbanmap.data import resize  # noqa: E402
from urbanmap.hsv import HSVParams, road_mask_np  # noqa: E402
from urbanmap.infer import load_generator, load_registry, overlay, run_pipeline  # noqa: E402
from urbanmap.metrics import all_scores  # noqa: E402

st.set_page_config(page_title="UrbanMap Gen", layout="wide")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SIDE = 2048


def discover_models():
    reg = {m["name"]: m for m in load_registry(ROOT / "app" / "models_registry.json")}
    ck_dir = Path(os.environ.get("URBANMAP_CKPT_DIR", ROOT / "checkpoints"))
    for p in sorted(ck_dir.glob("**/*.pt")):
        name = p.stem if p.stem not in ("best", "last") else p.parent.name
        reg.setdefault(name, dict(name=name, path=str(p)))
    out = {}
    for n, m in reg.items():
        path = Path(m["path"])
        path = path if path.is_absolute() else ROOT / path
        m["abs_path"] = str(path)
        m["available"] = path.exists()
        out[n] = m
    return out


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model(path: str, arch: str | None):
    G, cfg = load_generator(path, DEVICE, {"generator": arch} if arch else None)
    return G, cfg


@st.cache_data
def hsv_params():
    return HSVParams.load(ROOT / "configs" / "hsv_params.json")


def to_png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


st.title("UrbanMap Gen — image aérienne → carte routière (Pix2Pix U-Net + PatchGAN)")
models = discover_models()
avail = [n for n, m in models.items() if m["available"]]
missing = [n for n, m in models.items() if not m["available"]]

with st.sidebar:
    st.header("Paramètres")
    chosen = st.multiselect("Modèles", avail, default=[n for n in avail if models[n].get("default")] or avail[:1])
    use_classical = st.checkbox("Référence classique (traitement d'image)", value=False)
    zoom = st.select_slider("Échelle d'entrée (zoom)", options=["auto", 0.25, 0.33, 0.4267, 0.55, 0.7, 0.85, 1.0, 1.25],
                            value="auto",
                            help="auto = échelle choisie sur la validation pour chaque modèle. Les tuiles Maps (≈ zoom 17) "
                                 "correspondent à 0,4267 pour les modèles entraînés en 256 px. Diminuer pour une image plus zoomée.")
    overlap = st.slider("Chevauchement des tuiles (px)", 0, 128, 64, 16)
    max_side = st.slider("Taille max. de l'image traitée (px)", 256, MAX_SIDE, 1024, 128)
    if missing:
        st.caption("Checkpoints déclarés mais introuvables : " + ", ".join(missing))
    st.caption(f"Calcul : {DEVICE}")

up = st.file_uploader("Image satellite / aérienne (JPG, PNG, TIF)", type=["jpg", "jpeg", "png", "tif", "tiff"])
if up is None and os.environ.get("URBANMAP_DEMO_IMAGE"):  # test hook (automated checks)
    up = os.environ["URBANMAP_DEMO_IMAGE"]
if up is None:
    st.info("Importez une image pour commencer. Aucun modèle trouvé ?" if not avail else "Importez une image pour commencer.")
    if not avail:
        st.warning("Aucun checkpoint disponible : placez les fichiers .pt dans checkpoints/ ou complétez app/models_registry.json.")
    st.stop()

img = np.asarray(Image.open(up).convert("RGB"))
h, w = img.shape[:2]
s = min(1.0, max_side / max(h, w))
if s < 1:
    img = resize(img, (int(w * s), int(h * s)))
hsv = hsv_params()

results = {}
for name in chosen:
    m = models[name]
    try:
        G, cfg = get_model(m["abs_path"], m.get("arch"))
    except Exception as e:  # noqa: BLE001
        st.error(f"{name} : impossible de charger le checkpoint ({e})")
        continue
    if cfg.get("load_warning"):
        st.warning(f"{name} : {cfg['load_warning']} — architecture déclarée probablement incorrecte.")
    scale = m.get("scale", cfg.get("infer_scale", 256 / 600)) if zoom == "auto" else float(zoom)
    with st.spinner(f"{name} : génération…"):
        results[name] = run_pipeline(G, cfg, img, hsv, scale=scale, overlap=overlap, device=DEVICE)
        results[name]["scale"] = scale
if use_classical:
    results["classique"] = dict(mask=classical_roads(img, ClassicalParams()), map=None, seconds=0.0, scale=1.0)

tab1, tab2, tab3, tab4 = st.tabs(["Résultat", "Comparaison", "Métriques", "Téléchargement"])
with tab1:
    if results:
        name = st.selectbox("Modèle affiché", list(results))
        r = results[name]
        c = st.columns(4)
        c[0].image(img, caption="Image originale", use_container_width=True)
        if r["map"] is not None:
            c[1].image(r["map"], caption=f"Carte générée ({name})", use_container_width=True)
        c[2].image(r["mask"].astype(np.uint8) * 255, caption="Masque routier extrait (HSV)", use_container_width=True)
        c[3].image(overlay(img, r["mask"]), caption="Superposition", use_container_width=True)
        st.caption(f"Échelle {r['scale']:.3f} — génération {r['seconds']:.2f} s — {r['mask'].mean()*100:.1f} % de pixels routiers")
with tab2:
    if results:
        cols = st.columns(len(results))
        for col, (n, r) in zip(cols, results.items()):
            col.markdown(f"**{n}**")
            if r["map"] is not None:
                col.image(r["map"], use_container_width=True)
            col.image(overlay(img, r["mask"]), use_container_width=True)
with tab3:
    st.write("Les métriques ne sont calculées que si une **référence** est fournie ; sans référence, la comparaison reste visuelle.")
    ref_kind = st.radio("Type de référence", ["Masque binaire (routes en blanc)", "Carte de référence (extraction HSV)"])
    ref_file = st.file_uploader("Référence", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ref")
    tol = st.slider("Tolérance spatiale (px)", 1, 10, 3)
    if ref_file is not None and results:
        ref = np.asarray(Image.open(ref_file).convert("RGB"))
        ref = resize(ref, (img.shape[1], img.shape[0]), Image.NEAREST if ref_kind.startswith("Masque") else Image.BICUBIC)
        gt = ref.mean(-1) > 127 if ref_kind.startswith("Masque") else road_mask_np(ref, hsv)
        rows = []
        for n, r in results.items():
            d = all_scores(r["mask"], gt, tol=tol)
            d["modèle"] = n
            rows.append(d)
        df = pd.DataFrame(rows).set_index("modèle")
        st.dataframe(df[["iou", "f1", "precision", "recall", "conn_recall", "conn_precision", "ruptures",
                         "n_comp_pred", "false_road_len_px"]].style.format("{:.3f}"))
        n0 = st.selectbox("Carte d'erreurs (vert = correct, rouge = fausse route, bleu = route manquée)", list(results))
        st.image(overlay(img, results[n0]["mask"], ref=gt), use_container_width=True)
        st.session_state["metrics"] = df.reset_index().to_dict("records")
with tab4:
    if results:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("input.png", to_png(img))
            for n, r in results.items():
                if r["map"] is not None:
                    z.writestr(f"{n}/generated_map.png", to_png(r["map"]))
                z.writestr(f"{n}/road_mask.png", to_png(r["mask"].astype(np.uint8) * 255))
                z.writestr(f"{n}/overlay.png", to_png(overlay(img, r["mask"])))
            meta = dict(models={n: dict(scale=r["scale"], seconds=r["seconds"]) for n, r in results.items()},
                        hsv=hsv.__dict__, overlap=overlap, metrics=st.session_state.get("metrics"))
            z.writestr("metadata.json", json.dumps(meta, indent=1, default=str))
        st.download_button("Télécharger tous les résultats (.zip)", buf.getvalue(), "urbanmap_results.zip", "application/zip")
