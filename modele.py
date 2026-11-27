import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
C0 = 299792458.0        # vitesse de la lumière (m/s)
ETA0 = 376.730313668    # impédance du vide (ohm)
FICHIER = "fits.xls"
# H (%) -> nom de la feuille à 310 K (le plasma correspond à H = 0)
FEUILLES = {0: "Pla310K", 23: "Hct23_310K", 39: "Hct39_310K",
            57: "Hct57_310K", 86: "Hct86_310K"}

def charger_donnees(fichier=FICHIER, fmin=1e8, fmax=2e10):
    """Retourne un tableau (H, f, eps_p, eps_pp) entre fmin et fmax (Hz)."""
    feuilles = pd.read_excel(fichier, sheet_name=list(FEUILLES.values()),
                             skiprows=[1], engine="xlrd")   # un dictionnaire {nom de feuille: tableau}
    morceaux = []
    for H, nom in FEUILLES.items():
        df = feuilles[nom]
        df = df[(df["f"] >= fmin) & (df["f"] <= fmax)]
        df = df[["f", "e'", "e''"]].rename(columns={"e'": "eps_p", "e''": "eps_pp"})
        df["H"] = H
        morceaux.append(df)
    return pd.concat(morceaux, ignore_index=True)
def preparer(D):
    """Range les données en tableaux : une ligne par valeur de H, une colonne par fréquence."""
    Hs = np.array(sorted(D["H"].unique()))
    tri = lambda h, col: D[D["H"] == h].sort_values("f")[col].values
    fs = np.sort(D[D["H"] == Hs[0]]["f"].values)
    ep = np.array([tri(h, "eps_p") for h in Hs])
    epp = np.array([tri(h, "eps_pp") for h in Hs])
    return Hs, fs, ep, epp

def eps_r(f, H, donnees):
    """Permittivité relative complexe eps' - j eps'' (convention e^{j w t}).
    f en Hz. Un des deux (f ou H) doit être un nombre seul, l'autre peut être une liste."""
    Hs, fs, ep, epp = donnees
    f = np.atleast_1d(np.asarray(f, dtype=float))
    ep_f = np.array([np.interp(f, fs, ep[i]) for i in range(len(Hs))])
    epp_f = np.array([np.interp(f, fs, epp[i]) for i in range(len(Hs))])
    e1 = PchipInterpolator(Hs, ep_f, axis=0)(H)
    e2 = PchipInterpolator(Hs, epp_f, axis=0)(H)
    return np.squeeze(e1 - 1j * e2)
def proprietes(f, H, donnees):
    """Grandeurs de propagation dans le sang (convention e^{j w t}).
    f en Hz, H en %. Un des deux peut être une liste, l'autre un nombre seul."""
    f = np.asarray(f, dtype=float)
    eps = eps_r(f, H, donnees)
    k0 = 2 * np.pi * f / C0              # nombre d'onde dans l'air (rad/m)
    k2 = k0 * np.sqrt(eps)               # constante de propagation complexe dans le sang
    eta2 = ETA0 / np.sqrt(eps)           # impédance du sang (ohm)
    beta = np.real(k2)                   # phase (rad/m)
    alpha = -np.imag(k2)                 # atténuation (Np/m)
    return {"eps": eps, "eps_p": np.real(eps), "eps_pp": -np.imag(eps),
            "k0": k0, "k2": k2, "eta2": eta2,
            "alpha": alpha, "beta": beta,
            "delta": 1 / alpha,          # profondeur de pénétration (m)
            "lam": 2 * np.pi / beta}     # longueur d'onde dans le sang (m)
def interface(f, H, donnees):
    """Coefficients de Fresnel à l'interface air-sang (incidence normale)."""
    p = proprietes(f, H, donnees)
    eta2 = p["eta2"]
    gamma = (eta2 - ETA0) / (eta2 + ETA0)          # coefficient de réflexion (champ E)
    t = 1 + gamma                                  # coefficient de transmission (champ E)
    R = np.abs(gamma) ** 2                         # puissance réfléchie
    T = np.abs(t) ** 2 * np.real(1 / eta2) / (1 / ETA0)   # puissance entrant dans le sang
    return {"gamma": gamma, "t": t, "R": R, "T": T, "bilan": R + T}
def champs(f, H, donnees, E0=1.0, n=1500):
    """Champs E(z) : air pour z < 0 (sur une longueur d'onde), sang pour z > 0 (sur 3 delta)."""
    p = proprietes(f, H, donnees)
    r = interface(f, H, donnees)
    k0, k2 = p["k0"], p["k2"]
    gamma, t = r["gamma"], r["t"]
    z_air = np.linspace(-C0 / f, 0, n)
    z_sang = np.linspace(0, 3 * p["delta"], n)
    Ei = E0 * np.exp(-1j * k0 * z_air)
    Er = gamma * E0 * np.exp(1j * k0 * z_air)
    Et = t * E0 * np.exp(-1j * k2 * z_sang)
    return {"z_air": z_air, "z_sang": z_sang, "Ei": Ei, "Er": Er, "Et": Et,
            "p": p, "r": r, "E0": E0}

def tracer_champs(f, H, donnees, fichier=None):
    """Trace la partie réelle des champs à t = 0, avec l'enveloppe d'atténuation."""
    c = champs(f, H, donnees)
    za, zs = c["z_air"] * 1000, c["z_sang"] * 1000          # en mm
    E0, alpha, t = c["E0"], c["p"]["alpha"], c["r"]["t"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(za, np.real(c["Ei"]), "--", color="tab:blue", label="incident")
    ax.plot(za, np.real(c["Er"]), "--", color="tab:orange", label="réfléchi")
    ax.plot(za, np.real(c["Ei"] + c["Er"]), color="k", label="total (air)")
    ax.plot(zs, np.real(c["Et"]), color="tab:red", label="transmis (sang)")
    env = np.abs(t) * E0 * np.exp(-alpha * c["z_sang"])
    ax.plot(zs, env, ":", color="tab:red", label="enveloppe e^(-αz)")
    ax.plot(zs, -env, ":", color="tab:red")
    ax.axvline(0, color="gray")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("E / E0 (à t = 0)")
    ax.set_title(f"f = {f/1e9:.2f} GHz, H = {H} %")
    ax.set_ylim(-1.1, 1.45)
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=110)
    return fig
def tracer_R_f(donnees, Hs=(30, 35, 40, 45, 50, 55), fmin=1e8, fmax=2e10, n=400, fichier=None):
    """R en fonction de la fréquence, une courbe par hématocrite."""
    f = np.geomspace(fmin, fmax, n)
    fig, ax = plt.subplots(figsize=(9, 5))
    for H in Hs:
        ax.plot(f / 1e9, interface(f, H, donnees)["R"], label=f"H = {H} %")
    ax.set_xscale("log")
    ax.set_xlabel("f (GHz)")
    ax.set_ylabel("R (puissance réfléchie)")
    ax.set_title("Réflexion air-sang en fonction de la fréquence")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=110)
    return fig

def tracer_R_H(donnees, freqs=(0.5e9, 1e9, 2e9, 5e9), fichier=None):
    """R en fonction de l'hématocrite, une courbe par fréquence."""
    Hg = np.linspace(30, 55, 51)
    fig, ax = plt.subplots(figsize=(9, 5))
    for f in freqs:
        ax.plot(Hg, interface(f, Hg, donnees)["R"], label=f"f = {f/1e9:g} GHz")
    ax.set_xlabel("Hématocrite H (%)")
    ax.set_ylabel("R (puissance réfléchie)")
    ax.set_title("Réflexion air-sang en fonction de l'hématocrite")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=110)
    return fig
def sensibilite(donnees, freqs, Hmin=30, Hmax=55, n=101, dR_mesure=0.01):
    """Pour chaque fréquence : pente |dR/dH|, monotonie, et erreur sur H pour une erreur dR_mesure sur R."""
    Hg = np.linspace(Hmin, Hmax, n)
    lignes = []
    for f in freqs:
        R = interface(f, Hg, donnees)["R"]
        dR = np.abs(np.gradient(R, Hg))                      # pente de R(H), en 1/%
        monotone = bool(np.all(np.diff(R) < 0) or np.all(np.diff(R) > 0))
        lignes.append({"f (GHz)": f / 1e9, "R(Hmin)": R[0], "R(Hmax)": R[-1],
                       "|dR/dH| moyen": dR.mean(), "|dR/dH| min": dR.min(),
                       "monotone": monotone,
                       "dH pour dR=0.01 (%)": dR_mesure / dR.mean()})
    return pd.DataFrame(lignes)

def tracer_sensibilite(donnees, fmin=1e8, fmax=2e10, n=300, fichier=None):
    """Sensibilité moyenne |dR/dH| en fonction de la fréquence. Retourne le tableau complet."""
    fs = np.geomspace(fmin, fmax, n)
    S = sensibilite(donnees, fs)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(S["f (GHz)"], S["|dR/dH| moyen"] * 1000)
    ax.set_xscale("log")
    ax.set_xlabel("f (GHz)")
    ax.set_ylabel("|dR/dH| moyen (10^-3 par %)")
    ax.set_title("Sensibilité de R à l'hématocrite (H entre 30 et 55 %)")
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=110)
    return S
def retrouver_H(R_mesure, f, donnees, Hmin=30, Hmax=55, bruit_R=0.01):
    """Retrouve H (%) à partir d'une valeur de R mesurée à la fréquence f.
    Retourne un dictionnaire : H, pente locale, incertitude sur H pour une erreur bruit_R sur R, message."""
    Hg = np.linspace(Hmin, Hmax, 501)
    R = interface(f, Hg, donnees)["R"]
    if R_mesure < R.min() or R_mesure > R.max():
        return {"H": np.nan, "pente": np.nan, "incertitude": np.nan,
                "message": "R hors de la plage couverte par le modèle"}
    ordre = np.argsort(R)                                   # np.interp veut des valeurs croissantes
    H = float(np.interp(R_mesure, R[ordre], Hg[ordre]))
    pente = float(np.abs(np.gradient(R, Hg))[np.abs(Hg - H).argmin()])
    return {"H": H, "pente": pente, "incertitude": bruit_R / pente, "message": "ok"}
if __name__ == "__main__":
    D = charger_donnees()
    donnees = preparer(D)
    f = 1e9

    print("A) Sans erreur sur R, f = 1 GHz")
    for Hv in [30, 35, 40, 45, 50, 55]:
        Rm = float(interface(f, Hv, donnees)["R"])
        r = retrouver_H(Rm, f, donnees)
        print("  H vrai =", Hv, " R =", round(Rm, 5), " H retrouvé =", round(r["H"], 3),
              " erreur =", round(r["H"] - Hv, 4))

    print("B) H vrai = 40 %, R avec une erreur ajoutée, f = 1 GHz")
    R40 = float(interface(f, 40, donnees)["R"])
    print("  R(40 %) =", round(R40, 5))
    for erreur in [-0.01, -0.005, -0.002, 0, 0.002, 0.005, 0.01]:
        r = retrouver_H(R40 + erreur, f, donnees)
        H_txt = "---" if np.isnan(r["H"]) else round(r["H"], 2)
        print("  erreur sur R =", erreur, " R =", round(R40 + erreur, 5), " H retrouvé =", H_txt, " (", r["message"], ")")
