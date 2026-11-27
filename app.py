# Application Streamlit : réflexion électromagnétique à l'interface air-sang
# Lancement :  python -m streamlit run app.py
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from modele import (charger_donnees, preparer, proprietes, interface, champs,
                    tracer_champs, tracer_R_f, tracer_R_H, sensibilite, retrouver_H)
plt.rcParams["axes.prop_cycle"] = plt.cycler(
    color=["#F8BBD0", "#F06292", "#E91E8C", "#C2185B", "#7B1FA2", "#4A148C"])
st.set_page_config(page_title="Interface air-sang", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;1,500&family=Poppins:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: #C2185B; }

[data-testid="stMetricValue"] { color: #C2185B; }

.auteurs {
    background: linear-gradient(135deg, #FFE0EF, #FFC1DD);
    border-radius: 18px;
    padding: 14px 24px;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 4px 14px rgba(233, 30, 140, 0.18);
}
.auteurs .nom {
    font-family: 'Playfair Display', serif;
    font-style: italic;
    font-size: 1.6rem;
    color: #AD1457;
}
.auteurs .coeur { color: #E91E8C; font-size: 1.3rem; margin: 0 10px; }
.auteurs .filiere {
    font-size: 0.85rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #880E4F;
    margin-top: 4px;
    .info-rose {
    background-color: #FFE0EF;
    color: #880E4F;
    border-left: 5px solid #E91E8C;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 1rem;
}
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="auteurs">
    <span class="nom">El Hali Weam</span>
    <span class="coeur">♡</span>
    <span class="nom">El Malih Zineb</span>
    <div class="filiere">Filière GSR1</div>
</div>
""", unsafe_allow_html=True)
DOSSIER = os.path.dirname(os.path.abspath(__file__))
H_MESURES = (0, 23, 39, 57, 86)          # valeurs de H présentes dans fits.xls
F_MIN, F_MAX = 1e8, 2e10                 # domaine de fréquence retenu (Hz)


@st.cache_data(show_spinner="Lecture des données ...")
def charger():
    """Lit blood_310K.csv (rapide). S'il n'existe pas, lit fits.xls (≈ 10 s) et crée le CSV."""
    csv = os.path.join(DOSSIER, "blood_310K.csv")
    if os.path.exists(csv):
        D = pd.read_csv(csv)
    else:
        D = charger_donnees(os.path.join(DOSSIER, "fits.xls"), fmin=F_MIN, fmax=F_MAX)
        D.to_csv(csv, index=False)
    return preparer(D)


@st.cache_data(show_spinner="Calcul de la sensibilité ...")
def courbe_sensibilite(bruit):
    fs = np.geomspace(F_MIN, F_MAX, 200)
    return sensibilite(charger(), fs, dR_mesure=bruit)


def afficher(fig):
    st.pyplot(fig)
    plt.close(fig)


st.title("Réflexion électromagnétique à l'interface air–sang")
st.caption("Outil pédagogique : simulation uniquement. Il ne constitue ni un outil clinique "
           "ni un moyen validé de diagnostic de l'anémie.")

donnees = charger()

# ------------------------------------------------------------------ Paramètres
st.sidebar.header("Paramètres")
f_GHz = st.sidebar.slider("Fréquence f (GHz)", 0.1, 20.0, 1.0, 0.1)
H = st.sidebar.slider("Hématocrite H (%)", 30, 55, 40, 1)
Hs_cmp = st.sidebar.multiselect("H à comparer (courbes)", [30, 35, 40, 45, 50, 55],
                                default=[30, 35, 40, 45, 50, 55])
Hs_cmp = Hs_cmp or [H]
bruit = st.sidebar.slider("Erreur fictive sur R (pour la résolution)", 0.001, 0.02, 0.01, 0.001)
st.sidebar.markdown("**Température : 310 K (≈ 37 °C)**")
st.sidebar.caption(
    "Plage de validité retenue : f de 0,1 à 20 GHz, H de 30 à 55 %. "
    "Données aux seules valeurs H = 0, 23, 39, 57 et 86 % : les autres valeurs de H sont interpolées."
)
f = f_GHz * 1e9

if H not in H_MESURES:
    st.markdown(
        f'<div class="info-rose">H = {H} % ne figure pas dans les données : '
        f'ε*r est <b>interpolé</b> entre les valeurs voisines (PCHIP).</div>',
        unsafe_allow_html=True)
# --------------------------------------------------------------------- Calculs
p = proprietes(f, H, donnees)
r = interface(f, H, donnees)
gamma, t = complex(r["gamma"]), complex(r["t"])
R, T = float(r["R"]), float(r["T"])

tab_milieu, tab_interface, tab_champs, tab_comp, tab_sens, tab_dosage = st.tabs(
    ["Milieu", "Interface", "Champs", "Comparaison", "Sensibilité", "Dosage simulé"])

# ----------------------------------------------------------------------- Milieu
with tab_milieu:
    st.subheader(f"Propriétés du sang à f = {f_GHz:g} GHz et H = {H} %")
    c = st.columns(4)
    c[0].metric("ε′r (sans unité)", f"{float(p['eps_p']):.2f}")
    c[1].metric("ε″r (sans unité)", f"{float(p['eps_pp']):.2f}")
    c[2].metric("α (Np/m)", f"{float(p['alpha']):.2f}")
    c[3].metric("δ = 1/α (mm)", f"{float(p['delta']) * 1000:.2f}")
    c = st.columns(3)
    c[0].metric("β (rad/m)", f"{float(p['beta']):.1f}")
    c[1].metric("λ dans le sang (mm)", f"{float(p['lam']) * 1000:.2f}")
    c[2].metric("η₂ (Ω)", f"{complex(p['eta2']):.2f}")
    st.latex(r"\tilde k_2 = k_0\sqrt{\varepsilon^*_r}, \quad \eta_2 = \frac{\eta_0}{\sqrt{\varepsilon^*_r}}, "
             r"\quad \alpha = -\mathrm{Im}(\tilde k_2), \quad \beta = \mathrm{Re}(\tilde k_2), \quad \delta = \frac{1}{\alpha}")
    st.caption("Convention e^{jωt} : ε*r = ε′r − j ε″r. ε″r contient déjà toutes les pertes, "
               "conduction ionique comprise : elle n'est pas ajoutée une seconde fois.")

    fs = np.geomspace(F_MIN, F_MAX, 300)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    grandeurs = [("eps_p", 1, "ε′r"), ("eps_pp", 1, "ε″r"),
                 ("alpha", 1, "α (Np/m)"), ("delta", 1000, "δ (mm)")]
    for ax, (cle, facteur, nom) in zip(axes.ravel(), grandeurs):
        for h in Hs_cmp:
            ax.plot(fs / 1e9, proprietes(fs, h, donnees)[cle] * facteur, label=f"H = {h} %")
        ax.axvline(f_GHz, color="gray", ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("f (GHz)")
        ax.set_ylabel(nom)
        ax.grid(alpha=.3, which="both")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    afficher(fig)

    with st.expander("Origine physique des pertes"):
        st.markdown(
            "- **Conduction ionique** (ions du plasma et des cellules) : domine aux basses fréquences ; elle contribue à ε″r comme σ/(ωε₀).\n"
            "- **Relaxation de l'eau libre** : domine aux fréquences micro-ondes (GHz) et explique la forte valeur de ε′r (environ 60).\n"
            "- **Polarisation des interfaces cellulaires** (membranes des globules rouges) : dispersion aux fréquences plus basses, "
            "c'est elle qui lie les propriétés au taux d'hématocrite H.\n"
            "- **Relaxation des protéines** : contribution plus faible.")

# -------------------------------------------------------------------- Interface
with tab_interface:
    st.subheader(f"Interface air–sang à f = {f_GHz:g} GHz et H = {H} %")
    st.latex(r"\Gamma = \frac{\eta_2-\eta_0}{\eta_2+\eta_0}, \quad t = 1+\Gamma, \quad R=|\Gamma|^2, "
             r"\quad T=|t|^2\,\frac{\mathrm{Re}(1/\eta_2)}{1/\eta_0}")
    c = st.columns(4)
    c[0].metric("Γ (complexe)", f"{gamma:.4f}")
    c[1].metric("|Γ|", f"{abs(gamma):.4f}")
    c[2].metric("phase de Γ (°)", f"{np.degrees(np.angle(gamma)):.1f}")
    c[3].metric("t = 1 + Γ", f"{t:.4f}")
    c = st.columns(3)
    c[0].metric("R (puissance réfléchie)", f"{R:.4f}")
    c[1].metric("T (puissance entrant dans le sang)", f"{T:.4f}")
    c[2].metric("R + T", f"{R + T:.6f}")
    if abs(R + T - 1) < 1e-9:
        st.success("Bilan énergétique vérifié : R + T = 1 (milieu semi-infini passif).")
    else:
        st.error("Le bilan R + T = 1 n'est pas vérifié : il y a une erreur dans le calcul.")

# ------------------------------------------------------------------------ Champs
with tab_champs:
    st.subheader("Champs incident, réfléchi et transmis")
    afficher(tracer_champs(f, H, donnees))
    ch = champs(f, H, donnees)
    ei_er = complex(ch["Ei"][-1] + ch["Er"][-1])
    et = complex(ch["Et"][0])
    st.write(f"Continuité en z = 0 : Ei + Er = {ei_er:.4f} et Et = {et:.4f} "
             f"(écart = {abs(ei_er - et):.1e}).")
    st.markdown(
        "Air (z < 0) : E = E₀ e^(−jk₀z) + Γ E₀ e^(+jk₀z), onde stationnaire partielle car |Γ| < 1.  \n"
        "Sang (z > 0) : E = t E₀ e^(−αz) e^(−jβz), amplitude décroissante.")
    st.write(f"Dans le sang, l'amplitude est divisée par e (≈ 2,7) sur δ = {float(p['delta']) * 1000:.1f} mm : "
             "la décroissance vient des pertes dans le volume (ε″r ≠ 0).")

# -------------------------------------------------------------------- Comparaison
with tab_comp:
    st.subheader("R(f) pour plusieurs hématocrites")
    afficher(tracer_R_f(donnees, Hs=tuple(Hs_cmp), fmin=F_MIN, fmax=F_MAX))
    st.subheader("R(H) à fréquence fixée")
    choix = st.multiselect("Fréquences à tracer (GHz)", [0.5, 1.0, 2.0, 5.0, 10.0],
                           default=[0.5, 1.0, 2.0, 5.0])
    freqs = sorted(set([round(f_GHz, 3)] + [float(x) for x in choix]))
    echelle = st.checkbox("Axe vertical de 0 à 1 (échelle réelle)", value=False)
    fig = tracer_R_H(donnees, freqs=tuple(g * 1e9 for g in freqs))
    if echelle:
        fig.axes[0].set_ylim(0, 1)
    afficher(fig)
    st.caption("Par défaut l'axe vertical est zoomé : R ne varie que de quelques centièmes entre 30 et 55 %.")

# ------------------------------------------------------------------- Sensibilité
with tab_sens:
    st.subheader("Sensibilité |∂R/∂H| sur 30–55 %")
    cand = st.multiselect("Fréquences candidates (GHz)", [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                          default=[0.5, 1.0, 2.0, 5.0, 10.0])
    if cand:
        tab = sensibilite(donnees, [g * 1e9 for g in cand], dR_mesure=bruit)
        tab = tab.rename(columns={"dH pour dR=0.01 (%)": f"dH pour dR={bruit:g} (%)"})
        st.dataframe(tab.round(5))
    S = courbe_sensibilite(bruit)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(S["f (GHz)"], S["|dR/dH| moyen"] * 1000)
    ax.axvline(f_GHz, color="gray", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("f (GHz)")
    ax.set_ylabel("|dR/dH| moyen (10⁻³ par %)")
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    afficher(fig)
    if S["monotone"].all():
        st.success("R(H) est monotone sur 30–55 % à toutes les fréquences du domaine : l'étalonnage est univoque.")
    else:
        st.warning("R(H) n'est pas monotone à certaines fréquences : l'étalonnage y est ambigu.")
    st.caption("La sensibilité est faible et varie peu avec la fréquence : le maximum affiché en bord de domaine "
               "n'est pas un optimum net.")

# ----------------------------------------------------------------------- Dosage
with tab_dosage:
    st.subheader(f"Estimer H à partir de R (f = {f_GHz:g} GHz)")
    mode = st.radio("Mode", ["Simuler une mesure", "Saisir une valeur de R"], horizontal=True)
    Hg = np.linspace(30, 55, 501)
    Rg = np.asarray(interface(f, Hg, donnees)["R"])
    monotone = bool(np.all(np.diff(Rg) < 0) or np.all(np.diff(Rg) > 0))
    st.caption(f"À cette fréquence, R varie de {Rg[0]:.4f} (H = 30 %) à {Rg[-1]:.4f} (H = 55 %).")

    H_vrai = None
    if mode == "Simuler une mesure":
        H_vrai = st.slider("H « inconnu » (%)", 30, 55, 40, 1)
        erreur = st.slider("Erreur ajoutée sur R (fictive)", -0.01, 0.01, 0.0, 0.0005, format="%.4f")
        R_mes = float(interface(f, H_vrai, donnees)["R"]) + erreur
    else:
        R_mes = st.number_input("Valeur de R mesurée", min_value=0.0, max_value=1.0,
                                value=round(float(R), 4), step=0.0005, format="%.4f")

    res = retrouver_H(R_mes, f, donnees, bruit_R=bruit)
    c = st.columns(3)
    c[0].metric("R utilisé", f"{R_mes:.5f}")
    if np.isnan(res["H"]):
        st.error("R hors de la plage couverte par le modèle (H = 30–55 %) : estimation impossible.")
    else:
        c[1].metric("H estimé (%)", f"{res['H']:.2f}")
        if H_vrai is not None:
            c[2].metric("Erreur de reconstruction (points de H)", f"{res['H'] - H_vrai:+.2f}")
        st.write(f"Pente locale |dR/dH| = {res['pente']:.2e} par %. Pour une erreur de ±{bruit:g} sur R, "
                 f"l'incertitude sur H est d'environ ±{res['incertitude']:.1f} points.")
        if res["pente"] < 3e-4:
            st.warning("La courbe R(H) est très plate ici : l'estimation de H est très sensible au bruit.")
        if res["incertitude"] > 5:
            st.warning("L'incertitude dépasse 5 points d'hématocrite : l'estimation est peu informative.")
        if not monotone:
            st.warning("R(H) n'est pas monotone à cette fréquence : la solution n'est pas unique.")

with st.expander("Sources, hypothèses et limites"):
    st.markdown(
        "- **Données** : fichiers `fits.xls` et `parameter.xls` fournis avec le cahier des charges "
        "(réf. 1 : Wolf et al., 2011), feuilles à 310 K, H = 0, 23, 39, 57, 86 %. "
        "`blood_310K.csv` est une copie extraite de `fits.xls` (0,1 à 20 GHz) pour accélérer le démarrage.\n"
        "- **Interpolation** en H : PCHIP sur ε′r et ε″r à chaque fréquence ; interpolation linéaire en f.\n"
        "- **Modèle** : air assimilé au vide, sang homogène, isotrope et semi-infini, onde plane en incidence normale.\n"
        "- **Limites** : un échantillon réel a une épaisseur finie, des parois et des effets de surface ; "
        "d'autres facteurs que H (température, composition du plasma, sédimentation) modifient ε*r.")
