"""App Streamlit — détection de constructions illégales (Seine-Saint-Denis).

 Lancer : streamlit run app/app.py
"""
import numpy as np
import streamlit as st
from PIL import Image

import inference as inf

st.set_page_config(page_title="Constructions illégales — 93", layout="wide", page_icon="🛰️")

PAGES = ["Contexte", "Données", "Modélisation", "Métriques", "Démo détection", "Bilan"]


@st.cache_resource
def get_model():
    return inf.load_model()


@st.cache_data
def get_tiles():
    return inf.list_tiles()


@st.cache_data
def get_metrics(run_id):
    return inf.load_metrics(run_id)


# ─────────────────────────────── Pages ───────────────────────────────

def page_contexte():
    st.title("Détection de constructions illégales par segmentation sémantique")
    st.markdown(
        """
**Objectif** : repérer du bâti présent sur l'orthophoto IGN mais absent de la
BDTOPO (référentiel des constructions déclarées). Sur la Seine-Saint-Denis (93),
la comparaison pixel à pixel entre la prédiction du modèle et le masque BDTOPO
isole les candidats « non déclarés ».

**Chaîne** : orthophoto IGN 2021 (0,15 m/px) → tuiles 256×256 → SegFormer-B0
(6 classes) → masque prédit → différence avec BDTOPO sur la classe *bâtiment*.

**6 classes** : fond, bâtiment, route, végétation, eau, sport.

La démo tourne en local, sur CPU, avec inférence live sur les tuiles du dataset.
"""
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Tuiles disponibles", len(get_tiles()))
    c2.metric("Résolution", "0,15 m/px")
    c3.metric("Surface / pixel", f"{inf.PX_AREA_M2:.4f} m²")


def page_donnees():
    st.title("Jeu de données")
    st.markdown(
        """
100 tuiles 256×256 extraites de l'orthophoto IGN 2021 sur la Seine-Saint-Denis.
Les masques sont dérivés de la BDTOPO (6 classes, valeurs 0–5).
"""
    )
    tiles = get_tiles()
    idx = st.slider("Tuile à visualiser", 0, len(tiles) - 1, 0)
    fname = tiles[idx]
    img, msk = inf.load_tile(fname)
    st.caption(fname)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Orthophoto IGN")
        st.image(img, use_container_width=True)
    with c2:
        st.subheader("Masque BDTOPO (référence)")
        msk_arr = np.array(msk.resize((inf.IMG_SIZE, inf.IMG_SIZE), Image.NEAREST), dtype=np.int64)
        st.image(inf.colorize(msk_arr), use_container_width=True)
    st.subheader("Répartition des classes sur cette tuile")
    stats = inf.class_stats_for_tile(msk_arr)
    if stats:
        rows = [{"classe": s["classe"], "pixels": s["pixels"], "part %": round(s["part"] * 100, 1)}
                for s in stats]
        st.dataframe(rows, hide_index=True)

    st.subheader("Distribution des classes — split d'entraînement")
    st.markdown(
        """
Le déséquilibre des classes est le point critique du projet : sans rééquilibrage,
un modèle prédirait le fond partout. Cette distribution (mesurée sur le split
d'entraînement) sert de base au calcul des poids par *median frequency balancing*.
"""
    )
    dist = get_metrics(7).get("class_distribution")
    if dist:
        freqs = dist["train_frequencies"]
        counts = dist["train_counts"]
        weights = dist["class_weights"]
        rows = [
            {"classe": inf.NAMES[i], "pixels": f"{counts[i]:,}".replace(",", " "),
             "part %": round(freqs[i] * 100, 2), "poids (loss)": round(weights[i], 3)}
            for i in range(inf.NUM_CLASSES)
        ]
        st.dataframe(rows, hide_index=True)
        st.bar_chart({inf.NAMES[i]: freqs[i] * 100 for i in range(inf.NUM_CLASSES)})
        st.caption(
            "La route (0,4 %) est ~160× plus rare que le fond → poids 18,8 contre 0,12. "
            "Sur le dataset brut complet, le fond pèse 66 % et le bâtiment 18 % (cf. rapport)."
        )


def page_modelisation():
    st.title("Modélisation & entraînement")
    st.markdown(
        """
**Deux architectures, deux rôles.** Un **U-Net** convolutionnel entraîné *from
scratch* a servi de baseline exploratoire ; il a montré qu'un réseau non
pré-entraîné plafonnait sur ce jeu déséquilibré, ce qui a motivé le passage à un
**SegFormer-B0** (Transformer pré-entraîné, ~13 M de paramètres). La comparaison
chiffrée ci-dessous porte donc sur deux réglages du SegFormer (runs 6 et 7), qui
isolent l'effet de la perte à architecture constante. C'est ce SegFormer-B0 —
minuscule et exécutable sur CPU — qui est embarqué dans la démo.
"""
    )
    st.dataframe(
        [
            {"modèle": "U-Net", "nature": "CNN from scratch", "rôle": "baseline exploratoire"},
            {"modèle": "SegFormer-B0", "nature": "Transformer pré-entraîné (nvidia/mit-b0)",
             "rôle": "architecture récente, embarquée dans la démo"},
        ],
        hide_index=True,
    )

    cfg = get_metrics(7).get("config", {})
    st.subheader("Protocole d'entraînement (run 7)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entrée", f"{cfg.get('img_size', 256)}×{cfg.get('img_size', 256)}")
    bs = cfg.get("batch_size", 4) * cfg.get("grad_accum_steps", 4)
    c2.metric("Batch effectif", f"{cfg.get('batch_size', 4)}×{cfg.get('grad_accum_steps', 4)} = {bs}")
    c3.metric("Epochs", cfg.get("epochs", 50))
    c4, c5, c6 = st.columns(3)
    c4.metric("Perte", cfg.get("loss_kind", "ce_dice").upper().replace("_", " + "))
    c5.metric("Scheduler", cfg.get("scheduler_kind", "onecycle"))
    c6.metric("AMP", "oui" if cfg.get("use_amp") else "non")
    st.caption(
        "Split 80/20 (47 179 / 11 795 tuiles), augmentations géométriques (flips, rotations), "
        "gradient clipping, sur-échantillonnage des tuiles contenant des bâtiments."
    )

    st.subheader("Rééquilibrage : median frequency balancing")
    dist = get_metrics(7).get("class_distribution")
    if dist:
        w = dist["class_weights"]
        rows = [{"classe": inf.NAMES[i], "poids dans la loss": round(w[i], 3)}
                for i in range(inf.NUM_CLASSES)]
        st.dataframe(rows, hide_index=True)
        st.caption("Les classes rares pèsent davantage : route 18,8 vs fond 0,12. "
                   "Le passage de *weighted CE* (run 6) à *CE + Dice* (run 7) a surtout aidé les classes minoritaires.")

    st.subheader("Courbes d'apprentissage")
    curves = inf.training_artifact(7, "training_curves.png")
    lr = inf.training_artifact(7, "lr_finder.png")
    cc, cl = st.columns(2)
    with cc:
        if curves:
            st.image(curves, caption="Courbes train/val (run 7)", use_container_width=True)
    with cl:
        if lr:
            st.image(lr, caption="LR finder : zone rapide ~1e-2, max LR retenu plus conservateur (1e-4)", use_container_width=True)

    st.subheader("Diagnostic de généralisation")
    diag = get_metrics(7).get("diagnostics", {})
    if diag:
        d1, d2, d3 = st.columns(3)
        d1.metric("Gap train/val (mIoU fg)", f"{diag.get('train_val_miou_fg_gap', 0):.3f}")
        ov = diag.get("total_overflow_steps", 0)
        d2.metric("Overflows AMP", f"{ov} / ~41 100")
        d3.metric("Best epoch", diag.get("best_epoch", "—"))
        st.caption("Gap ~0,07 : pas de surapprentissage marqué. Overflows à 0,05 % : entraînement numériquement stable.")


def _metric_row(m6, m7, key, label, fmt="{:.3f}"):
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    c1.write(label)
    c2.metric("Run 6", fmt.format(m6[key]))
    c3.metric("Run 7", fmt.format(m7[key]))


def page_metriques():
    st.title("Métriques — run 6 vs run 7")
    st.markdown(
        """
Deux entraînements SegFormer-B0, 50 epochs chacun. Seule la fonction de perte
change : **weighted CE** (run 6) vs **CE + Dice** (run 7).
"""
    )
    m6 = get_metrics(6)["final_val_metrics"]
    m7 = get_metrics(7)["final_val_metrics"]

    st.subheader("Scores globaux (validation)")
    _metric_row(m6, m7, "mean_iou", "mIoU (6 classes)")
    _metric_row(m6, m7, "mean_iou_fg", "mIoU foreground")
    _metric_row(m6, m7, "mean_f1_fg", "mF1 foreground")
    _metric_row(m6, m7, "overall_acc", "Accuracy globale")

    st.subheader("Focus bâtiment (run 7) — la classe qui porte l'objectif métier")
    b = inf.LABEL2ID["batiment"]
    f1, f2, f3 = st.columns(3)
    f1.metric("Recall bâtiment", f"{m7['recall'][b]:.2%}",
              delta=f"{(m7['recall'][b] - m6['recall'][b]) * 100:+.1f} pts")
    f2.metric("IoU bâtiment", f"{m7['iou'][b]:.3f}",
              delta=f"{m7['iou'][b] - m6['iou'][b]:+.3f}")
    f3.metric("F1 bâtiment", f"{m7['f1'][b]:.3f}",
              delta=f"{m7['f1'][b] - m6['f1'][b]:+.3f}")
    st.caption("90 % de recall sur le bâtiment : c'est le chiffre clé pour la détection de non-déclaré.")

    st.subheader("Détail par classe (run 7)")
    names = inf.NAMES
    rows = []
    for i, n in enumerate(names):
        rows.append({
            "classe": n,
            "IoU run 6": round(m6["iou"][i], 3),
            "IoU run 7": round(m7["iou"][i], 3),
            "precision r7": round(m7["precision"][i], 3),
            "recall r7": round(m7["recall"][i], 3),
            "F1 r7": round(m7["f1"][i], 3),
        })
    st.dataframe(rows, hide_index=True)
    st.caption(
        "La *route* garde un IoU faible (0,027) malgré un recall de 0,80 : beaucoup de faux "
        "positifs, car la BDTOPO ne l'annote que par un trait central alors que la chaussée "
        "visible est bien plus large. Le gain principal du run 7 vient du Dice sur les classes minoritaires."
    )


def page_demo():
    st.title("Démo — détection de bâti non déclaré")
    st.markdown(
        """
On prédit la classe de chaque pixel avec le modèle du run 7, puis on compare la
classe *bâtiment* prédite au masque BDTOPO. Les pixels en **magenta** sont du
bâti détecté par le modèle mais absent de la BDTOPO → candidats « non déclarés ».
"""
    )
    tiles = get_tiles()
    c1, c2 = st.columns([3, 1])
    with c1:
        idx = st.slider("Choisir une tuile", 0, len(tiles) - 1, 0)
    with c2:
        st.caption("Modèle : SegFormer-B0, run 7")
    sim = st.checkbox("Mode simulation : retirer un bâtiment déclaré de la BDTOPO")
    st.caption(
        "Validation contrôlée : on efface un bâtiment du référentiel (comme s'il "
        "n'avait pas été déclaré) et on vérifie que le modèle le fait ressortir."
    )
    fname = tiles[idx]
    img, msk = inf.load_tile(fname)

    if st.button("Lancer l'inférence", type="primary"):
        with st.spinner("Inférence sur CPU…"):
            model = get_model()
            pred = inf.predict(model, img)
            res = inf.undeclared_building(pred, msk)

        st.subheader("Résultats")
        cA, cB = st.columns(2)
        with cA:
            st.caption("Orthophoto IGN")
            st.image(img, use_container_width=True)
        with cB:
            st.caption("Prédiction du modèle")
            st.image(inf.colorize(pred), use_container_width=True)

        cC, cD = st.columns(2)
        with cC:
            st.caption("Masque BDTOPO (référence)")
            msk_arr = np.array(msk.resize((inf.IMG_SIZE, inf.IMG_SIZE), Image.NEAREST), dtype=np.int64)
            st.image(inf.colorize(msk_arr), use_container_width=True)
        with cD:
            st.caption("Bâti non déclaré (magenta)")
            st.image(inf.highlight_undeclared(img, res["mask"]), use_container_width=True)

        st.subheader("Estimation de surface")
        m1, m2, m3 = st.columns(3)
        m1.metric("Bâti prédit (px)", f"{res['pred_building_px']:,}".replace(",", " "))
        m2.metric("Bâti BDTOPO (px)", f"{res['bdtopo_building_px']:,}".replace(",", " "))
        m3.metric("Bâti non déclaré", f"{res['pixels']:,}".replace(",", " "))
        s1, s2 = st.columns(2)
        s1.metric("Surface non déclarée", f"{res['surface_m2']:.1f} m²")
        s2.metric("Équivalent", f"{res['surface_m2']/100:.1f} ares")

        if res["pixels"] == 0:
            st.info("Aucun écart bâti sur cette tuile : le modèle et la BDTOPO coïncident.")
        elif res["pixels"] < 50:
            st.warning(f"Écart mineur ({res['pixels']} px) — probablement du bruit de bordure.")
        else:
            st.error(f"Écart notable : {res['pixels']} px soit ~{res['surface_m2']:.0f} m² à vérifier.")

        if sim:
            st.divider()
            st.subheader("Simulation — bâtiment déclaré retiré du référentiel")
            simres = inf.simulate_removed_building(pred, msk)
            if simres is None:
                st.info("Aucun bâtiment exploitable dans la BDTOPO de cette tuile : "
                        "choisir une tuile contenant du bâti déclaré.")
            else:
                st.markdown(
                    "On efface le plus grand bâtiment **déclaré** (en cyan) du masque BDTOPO, "
                    "comme s'il n'avait pas été déclaré. Le modèle devrait le faire ressortir "
                    "en **magenta** dans la détection de non-déclaré."
                )
                sc1, sc2 = st.columns(2)
                with sc1:
                    st.caption("Bâtiment retiré du référentiel (cyan)")
                    st.image(inf.outline_region(img, simres["removed"]), use_container_width=True)
                with sc2:
                    st.caption("Non-déclaré détecté après retrait (magenta)")
                    st.image(inf.highlight_undeclared(img, simres["mask"]), use_container_width=True)
                k1, k2, k3 = st.columns(3)
                k1.metric("Bâtiment retiré", f"{simres['removed_surface_m2']:.1f} m²")
                k2.metric("Récupéré par le modèle", f"{simres['detection_rate']:.0%}")
                k3.metric("Non-déclaré total", f"{simres['surface_m2']:.1f} m²")
                if simres["detection_rate"] >= 0.5:
                    st.success(
                        f"Le modèle ré-identifie {simres['detection_rate']:.0%} du bâtiment retiré "
                        "→ le pipeline détecte bien une construction absente du référentiel."
                    )
                else:
                    st.warning(
                        f"Le modèle ne récupère que {simres['detection_rate']:.0%} du bâtiment retiré "
                        "sur cette tuile (segmentation partielle)."
                    )


def page_bilan():
    st.title("Bilan")
    st.markdown(
        """
**Ce que montre la démo** : un SegFormer-B0 léger (~13 M de paramètres, 43 Mo de
poids) tourne en local sur CPU et produit une segmentation exploitable à
0,15 m/px. La différence entre la prédiction et le référentiel BDTOPO isole des
zones bâties potentiellement non déclarées.

**Limites** :
- la classe *route* reste peu fiable (IoU ~0,03) — classe fine et minoritaire ;
- 100 tuiles, soit un territoire réduit : à étendre pour une analyse départementaire ;
- un écart prédiction/BDTOPO n'est pas *toujours* une construction illégale
  (bris de BDTOPO, ombre, travaux déclarés non encore référencés) → à vérifier
  sur le terrain ou contre un cadastre récent.

**Piste** : croiser les candidats « non déclarés » avec les dates de l'orthophoto
et de la BDTOPO pour cibler les constructions postérieures au référentiel.
"""
    )


# ─────────────────────────────── Routing ───────────────────────────────

st.sidebar.title("Navigation")
page = st.sidebar.radio("Pages", PAGES)

if page == "Contexte":
    page_contexte()
elif page == "Données":
    page_donnees()
elif page == "Modélisation":
    page_modelisation()
elif page == "Métriques":
    page_metriques()
elif page == "Démo détection":
    page_demo()
else:
    page_bilan()
