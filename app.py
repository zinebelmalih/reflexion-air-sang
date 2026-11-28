# Application Streamlit : réflexion électromagnétique à l'interface air-sang
# Lancement :  python -m streamlit run app.py
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:          # l'application reste utilisable sans l'animation 3D
    PLOTLY_OK = False

from modele import (charger_donnees, preparer, proprietes, interface, champs,
                    tracer_champs, tracer_R_f, tracer_R_H, sensibilite, retrouver_H, C0, ETA0)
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
}
.info-rose {
    background-color: #FFE0EF;
    color: #880E4F;
    border-left: 5px solid #E91E8C;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 1rem;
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


# ====================================================== Animation 3D et dissipation
def champs_3d(f, H, donnees, n_air=160, n_sang=120):
    """Champs E et eta0*H des ondes incidente, réfléchie et transmise (amplitude incidente = 1)."""
    p = proprietes(f, H, donnees)
    r = interface(f, H, donnees)
    k0, k2, eta2 = float(p["k0"]), complex(p["k2"]), complex(p["eta2"])
    alpha, delta = float(p["alpha"]), float(p["delta"])
    gamma, t = complex(r["gamma"]), complex(r["t"])
    z_air = np.linspace(-0.75 * C0 / f, 0.0, n_air)      # 3/4 de longueur d'onde dans l'air
    z_sang = np.linspace(0.0, 3 * delta, n_sang)         # 3 profondeurs de pénétration
    onde_i = np.exp(-1j * k0 * z_air)
    onde_r = gamma * np.exp(1j * k0 * z_air)
    onde_t = t * np.exp(-1j * k2 * z_sang)

    def instant(phi):
        e = np.exp(1j * phi)                              # convention e^{j w t}, phi = w t
        return {"Ei": np.real(onde_i * e), "Er": np.real(onde_r * e), "Et": np.real(onde_t * e),
                "Ha": np.real((onde_i - onde_r) * e),
                "Ht": np.real(onde_t * (ETA0 / eta2) * e)}

    return {"z_air": z_air, "z_sang": z_sang, "instant": instant, "alpha": alpha, "delta": delta,
            "gamma": gamma, "t": t,
            "H_max": max(1 + abs(gamma), abs(t) * ETA0 / abs(eta2))}


def figure_3d(f, H, donnees, avec_H=False, gain_sang=1, n_cycles=5, n_par_cycle=20):
    """Animation Plotly : ondes en rubans lumineux, sang rempli de cellules chauffées par l'onde."""
    c = champs_3d(f, H, donnees)
    za, zs = c["z_air"] * 1000, c["z_sang"] * 1000
    zero_a, zero_s = np.zeros_like(za), np.zeros_like(zs)
    Ez = 1.25
    Wy = max(1.25, 1.05 * c["H_max"]) if avec_H else 1.25
    arr = lambda x: np.round(x, 4).tolist()
    nom_t = "E transmis (sang)" if gain_sang == 1 else f"E transmis (sang) ×{gain_sang}"
    FOND, TEXTE = "#14080F", "#F8BBD0"
    CHAUD = [[0, "#2B0A1A"], [0.5, "#E91E8C"], [1, "#FFE0B2"]]     # sombre -> rose -> clair

    def ruban(x, e, couleur, opacite):
        """Nappe verticale entre l'axe et la courbe du champ."""
        n = len(x)
        return go.Surface(x=np.vstack([x, x]), y=np.zeros((2, n)), z=np.vstack([np.zeros(n), e]),
                          surfacecolor=np.zeros((2, n)), colorscale=[[0, couleur], [1, couleur]],
                          showscale=False, opacity=opacite, hoverinfo="skip", showlegend=False)

    e0 = c["instant"](0.0)
    traces = [
        ruban(za, e0["Ei"] + e0["Er"], "#CE93D8", 0.35),                    # 0 : ruban air
        ruban(zs, gain_sang * e0["Et"], "#FF4081", 0.55),                   # 1 : ruban sang
        go.Scatter3d(x=za, y=zero_a, z=e0["Ei"], mode="lines",
                     line=dict(color="#B388FF", width=5), name="E incident"),        # 2
        go.Scatter3d(x=za, y=zero_a, z=e0["Er"], mode="lines",
                     line=dict(color="#FF80AB", width=5), name="E réfléchi"),        # 3
        go.Scatter3d(x=zs, y=zero_s, z=gain_sang * e0["Et"], mode="lines",
                     line=dict(color="#FF4081", width=7), name=nom_t),               # 4
    ]
    dynamiques = [0, 1, 2, 3, 4]
    if avec_H:
        traces += [
            go.Scatter3d(x=za, y=e0["Ha"], z=zero_a, mode="lines",
                         line=dict(color="#80D8FF", width=4), name="η₀·H (air)"),
            go.Scatter3d(x=zs, y=e0["Ht"], z=zero_s, mode="lines",
                         line=dict(color="#FFD180", width=4), name="η₀·H (sang)"),
        ]
        dynamiques += [5, 6]

    # enveloppe e^(-αz)
    env = gain_sang * np.abs(c["t"]) * np.exp(-c["alpha"] * c["z_sang"])
    for sgn, leg in ((1, True), (-1, False)):
        traces.append(go.Scatter3d(x=zs, y=zero_s, z=sgn * env, mode="lines", showlegend=leg,
                                   line=dict(color=TEXTE, width=3, dash="dash"), name="enveloppe e^(−αz)"))

    # étiquettes + vitre à l'interface
    traces.append(go.Scatter3d(x=[za[0] * 0.5, zs[-1] * 0.5], y=[0, 0], z=[Ez, Ez], mode="text",
                               text=["AIR", "SANG"], textfont=dict(size=18, color=TEXTE),
                               showlegend=False, hoverinfo="skip"))
    traces.append(go.Mesh3d(x=[0, 0, 0, 0], y=[-Wy, Wy, Wy, -Wy], z=[-Ez, -Ez, Ez, Ez],
                            i=[0, 0], j=[1, 2], k=[2, 3], color="#FFFFFF", opacity=0.10,
                            showlegend=False, hoverinfo="skip"))

    # volume de sang (boîte rouge sombre translucide)
    bx, by, bz = [0, 0, 1, 1, 0, 0, 1, 1], [0, 1, 1, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1, 1, 1]
    traces.append(go.Mesh3d(
        x=[v * zs[-1] for v in bx], y=[-Wy + v * 2 * Wy for v in by], z=[-Ez + v * 2 * Ez for v in bz],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2], j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color="#B71C1C", opacity=0.18, showlegend=False, hoverinfo="skip"))

    # cellules du sang : plus elles sont près de la surface, plus elles chauffent
    rng = np.random.default_rng(3)
    N = 350
    cx = rng.uniform(0, zs[-1], N)
    traces.append(go.Scatter3d(
        x=cx, y=rng.uniform(-Wy, Wy, N), z=rng.uniform(-Ez, Ez, N), mode="markers",
        marker=dict(size=3, color=np.exp(-2 * c["alpha"] * cx / 1000), colorscale=CHAUD,
                    cmin=0, cmax=1, opacity=0.75),
        showlegend=False, hoverinfo="skip"))

    # sol coloré par la chaleur dissipée
    X = np.tile(zs, (2, 1))
    Y = np.tile(np.array([[-Wy], [Wy]]), (1, len(zs)))
    puissance = np.tile(np.exp(-2 * c["alpha"] * c["z_sang"]), (2, 1))
    traces.append(go.Surface(
        x=X, y=Y, z=np.full_like(X, -Ez), surfacecolor=puissance, colorscale=CHAUD, cmin=0, cmax=1,
        opacity=0.95, showscale=True, hoverinfo="skip",
        colorbar=dict(title=dict(text="Chaleur dissipée<br>(relative)", font=dict(color=TEXTE)),
                      tickfont=dict(color=TEXTE), len=0.55, x=1.0)))

    # images de l'animation
    images = []
    for k in range(n_cycles * n_par_cycle):
        e = c["instant"](2 * np.pi * (k % n_par_cycle) / n_par_cycle)
        z_air = np.vstack([zero_a, e["Ei"] + e["Er"]])
        z_sang = np.vstack([zero_s, gain_sang * e["Et"]])
        data = [go.Surface(z=arr(z_air)), go.Surface(z=arr(z_sang)),
                go.Scatter3d(z=arr(e["Ei"])), go.Scatter3d(z=arr(e["Er"])),
                go.Scatter3d(z=arr(gain_sang * e["Et"]))]
        if avec_H:
            data += [go.Scatter3d(y=arr(e["Ha"])), go.Scatter3d(y=arr(e["Ht"]))]
        images.append(go.Frame(data=data, traces=dynamiques, name=str(k)))

    fig = go.Figure(data=traces, frames=images)
    fig.update_layout(
        height=600, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=FOND, font=dict(family="Poppins, sans-serif", color=TEXTE),
        scene=dict(
            bgcolor=FOND,
            xaxis=dict(title="z (mm) : propagation", range=[float(za[0]), float(zs[-1])],
                       showgrid=False, zeroline=False, showbackground=False, color=TEXTE),
            yaxis=dict(visible=False, range=[-Wy, Wy]),
            zaxis=dict(visible=False, range=[-Ez, Ez]),
            aspectmode="manual", aspectratio=dict(x=2.6, y=1, z=1),
            camera=dict(eye=dict(x=1.2, y=-1.8, z=0.6))),
        legend=dict(orientation="h", y=1.0, font=dict(color=TEXTE)),
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.02, y=0.02, xanchor="left", yanchor="bottom",
            bgcolor="#C2185B", font=dict(color="white"),
            buttons=[
                dict(label="▶ Lecture", method="animate",
                     args=[None, dict(frame=dict(duration=45, redraw=True), fromcurrent=True,
                                      transition=dict(duration=0), mode="immediate")]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                        transition=dict(duration=0))])])])
    return fig


def figure_dissipation(f, H, donnees, d_mm):
    """Bilan de puissance dans le sang : puissance restante, absorbée (cumul) et carte de chaleur."""
    p = proprietes(f, H, donnees)
    r = interface(f, H, donnees)
    alpha, delta = float(p["alpha"]), float(p["delta"])
    R, T = float(r["R"]), float(r["T"])
    z = np.linspace(0, 4 * delta, 400) * 1000               # mm
    a = 2 * alpha / 1000                                    # 2α en 1/mm
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(z, 100 * T * np.exp(-a * z), color="#7B1FA2", label="puissance qui circule encore à la profondeur z")
    ax1.plot(z, 100 * T * (1 - np.exp(-a * z)), color="#E91E8C", label="puissance déjà absorbée (cumul)")
    ax1.fill_between(z, 100 * T * (1 - np.exp(-a * z)), color="#E91E8C", alpha=.18)
    ax1.axhline(100 * R, ls=":", color="gray")
    ax1.text(z[-1], 100 * R, f"réfléchie : R = {100 * R:.1f} %  ", ha="right", va="bottom", color="gray")
    ax1.axvline(delta * 1000, ls="--", color="gray")
    ax1.text(delta * 1000, 45, " δ", color="#880E4F")
    if d_mm <= z[-1]:
        ax1.axvline(d_mm, color="k", lw=1)
        ax1.text(d_mm, 97, " d", va="top")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("% de la puissance incidente")
    ax1.legend(fontsize=8, loc="center right")
    ax1.grid(alpha=.3)
    ax2.imshow(np.exp(-a * z)[None, :], aspect="auto", cmap="RdPu", vmin=0, vmax=1,
               extent=[0, z[-1], 0, 1])
    ax2.set_yticks([])
    ax2.set_xlim(0, z[-1])
    ax2.set_xlabel("profondeur z dans le sang (mm)")
    ax2.set_title("chaleur dégagée par unité de volume : p(z)/p(0) = e^(−2αz)", fontsize=9)
    fig.tight_layout()
    bilan = {"R": R, "T": T, "absorbee_d": T * (1 - np.exp(-a * d_mm)), "restante_d": T * np.exp(-a * d_mm),
             "z90": np.log(10) / a, "delta": delta * 1000}
    return fig, bilan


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

tab_milieu, tab_interface, tab_champs, tab_anim, tab_comp, tab_sens, tab_dosage = st.tabs(
    ["Milieu", "Interface", "Champs", "Animation 3D", "Comparaison", "Sensibilité", "Dosage simulé"])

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
    st.caption("Convention e^(jωt) : ε*r = ε′r − j ε″r. ε″r contient déjà toutes les pertes, "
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


# ------------------------------------------------------------------ Animation 3D
with tab_anim:
    st.subheader(f"Onde entrant dans le sang (f = {f_GHz:g} GHz, H = {H} %)")
    if not PLOTLY_OK:
        st.warning("La bibliothèque plotly n'est pas installée : tape `python -m pip install plotly` "
                   "puis relance l'application.")
    else:
        c1, c2 = st.columns(2)
        avec_H = c1.checkbox("Afficher aussi le champ magnétique (η₀·H)", value=False)
        gain = c2.select_slider("Agrandir le champ E dans le sang (visualisation)", options=[1, 2, 3, 5], value=1)
        try:
            st.plotly_chart(figure_3d(f, H, donnees, avec_H=avec_H, gain_sang=gain))
        except Exception as erreur:
            st.error(f"Animation indisponible : {erreur}")
        st.caption("Appuie sur ▶ Lecture. Clique-glisse pour tourner la scène, molette pour zoomer. "
                   "Violet clair : onde incidente ; rose : onde réfléchie ; rose vif : onde transmise, qui s'amortit. "
                   "Les cellules et le sol sont colorés par la chaleur dégagée : clair en surface, sombre en profondeur.")
    tr = complex(t)
    st.markdown(
        f"- Le champ électrique transmis a une amplitude |t| = **{abs(tr):.2f}** fois celle de l'onde incidente "
        f"(échelle réelle si l'agrandissement vaut 1). Le sang a une impédance faible (|η₂| ≈ {abs(complex(p['eta2'])):.0f} Ω "
        f"contre 377 Ω pour l'air) : E y est petit et H grand.\n"
        f"- L'onde réfléchie (R = **{R:.2f}** de la puissance) forme avec l'onde incidente une onde stationnaire partielle dans l'air.\n"
        f"- Dans le sang l'amplitude décroît comme e^(−αz) avec δ = **{float(p['delta']) * 1000:.1f} mm**.")

    st.subheader("Dissipation de l'énergie dans le sang")
    st.latex(r"p(z)=\tfrac12\,\omega\,\varepsilon_0\,\varepsilon''_r\,|E(z)|^2 \;\propto\; e^{-2\alpha z}")
    st.caption("La puissance perdue par l'onde devient de la chaleur dans le sang (conduction ionique et relaxation "
               "de l'eau, contenues dans ε″r). Elle décroît deux fois plus vite que l'amplitude du champ.")
    d_mm = st.slider("Épaisseur de sang considérée d (mm)", 1, 100, 30)
    fig_d, bilan = figure_dissipation(f, H, donnees, d_mm)
    c = st.columns(4)
    c[0].metric("Réfléchie (R)", f"{100 * bilan['R']:.1f} %")
    c[1].metric(f"Absorbée sur {d_mm} mm", f"{100 * bilan['absorbee_d']:.1f} %")
    c[2].metric(f"Reste au-delà de {d_mm} mm", f"{100 * bilan['restante_d']:.1f} %")
    c[3].metric("Profondeur de 90 % d'absorption", f"{bilan['z90']:.1f} mm")
    afficher(fig_d)
    st.caption(f"Bilan : {100 * bilan['R']:.1f} % + {100 * bilan['absorbee_d']:.1f} % + {100 * bilan['restante_d']:.1f} % = "
               f"{100 * (bilan['R'] + bilan['absorbee_d'] + bilan['restante_d']):.1f} % de la puissance incidente.")

with st.expander("Sources, hypothèses et limites"):
    st.markdown(
        "- **Données** : fichiers `fits.xls` et `parameter.xls` fournis avec le cahier des charges "
        "(réf. 1 : Wolf et al., 2011), feuilles à 310 K, H = 0, 23, 39, 57, 86 %. "
        "`blood_310K.csv` est une copie extraite de `fits.xls` (0,1 à 20 GHz) pour accélérer le démarrage.\n"
        "- **Interpolation** en H : PCHIP sur ε′r et ε″r à chaque fréquence ; interpolation linéaire en f.\n"
        "- **Modèle** : air assimilé au vide, sang homogène, isotrope et semi-infini, onde plane en incidence normale.\n"
        "- **Limites** : un échantillon réel a une épaisseur finie, des parois et des effets de surface ; "
        "d'autres facteurs que H (température, composition du plasma, sédimentation) modifient ε*r.")
