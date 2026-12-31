#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Banc de falsification durci pour la séparation empirique C7 vs C8 (v2).

Teste l'hypothèse de travail de la théorie C1-C8 sur les représentants
non spectraux de C5-C6 (LevinaBickel, SampleEn) face à C1-C4 :
  - Processus LINÉAIRES STATIONNAIRES (AR(1), ARMA(1,1), bruit rose) :
    C7 (bruit blanc) doit rejeter le nul sur C1-C4, tandis que C8 (IAAFT)
    doit contrôler le taux de faux positifs sur C5-C6.
  - Processus LINÉAIRE NON STATIONNAIRE (fBm H=0.5, marche aléatoire) :
    rapporté dans une catégorie diagnostique distincte afin de ne pas
    confondre les artefacts de périodicité FFT d'IAAFT avec un faux positif
    sur processus linéaire stationnaire.
  - Dynamiques NON LINÉAIRES DÉTERMINISTES (logistique r=4, Hénon, chirp
    cubique) et NON LINÉAIRES STOCHASTIQUES (GARCH(1,1), SETAR(2;1,1)) :
    rapportées séparément et globalement.

Améliorations statistiques v2 :
  1. Puissance par défaut : n_replicates=100, n_null=99 ; mode --quick
     (n_replicates=10, n_null=99) plafonné au statut
     MECANIQUE_VERIFIEE_PUISSANCE_INSUFFISANTE (jamais de confirmation
     statistique en dessous de 100 réplications par famille).
  2. Intervalles de confiance binomiaux de Wilson à 95 % par famille et sur
     les taux agrégés.
  3. Règle de décision principale contrôlant la multiplicité : p-valeur de
     Mahalanobis leave-one-out par sous-espace (p_C7 <= alpha, p_C8 <= alpha),
     doublée en diagnostic d'une règle max(|z|) corrigée de Šidák.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Assure l'import local de metrique_vecteur_tension.py quel que soit le cwd
_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from metrique_vecteur_tension import (  # noqa: E402
    charger_monolithe,
    vecteur_tension_invariant,
)

_NORM = NormalDist()


# ---------------------------------------------------------------------------
# Générateurs de familles synthétiques
# ---------------------------------------------------------------------------

def _gen_ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0.0, 1.0, n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + eps[i]
    return x[200:]


def _gen_arma11(
    n: int, phi: float, theta: float, rng: np.random.Generator
) -> np.ndarray:
    eps = rng.normal(0.0, 1.0, n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + eps[i] + theta * eps[i - 1]
    return x[200:]


def _gen_bruit_rose(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(0.0, 1.0, n)
    f = np.fft.rfftfreq(n)
    spec = np.fft.rfft(w)
    filtre = np.where(f > 0, 1.0 / np.sqrt(np.maximum(f, 1e-12)), 0.0)
    return np.fft.irfft(spec * filtre, n=n)


def _gen_fbm_h05(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.cumsum(rng.normal(0.0, 1.0, n))


def _gen_logistique(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n + 300)
    x[0] = float(rng.uniform(0.15, 0.85))
    for i in range(1, len(x)):
        x[i] = 4.0 * x[i - 1] * (1.0 - x[i - 1])
    return x[300:]


def _gen_henon(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n + 300)
    y = np.zeros(n + 300)
    x[0] = float(rng.uniform(-0.2, 0.2))
    y[0] = float(rng.uniform(-0.2, 0.2))
    for i in range(1, len(x)):
        x[i] = 1.0 - 1.4 * x[i - 1] ** 2 + y[i - 1]
        y[i] = 0.3 * x[i - 1]
    return x[300:]


def _gen_chirp_nonlineaire(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, 12.0 * np.pi, n)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    s = np.sin(t + 0.8 * np.sin(0.25 * t + phase)) + 0.35 * np.sin(2.0 * t) ** 3
    return s + rng.normal(0.0, 0.05, n)


def _gen_garch11(n: int, rng: np.random.Generator) -> np.ndarray:
    """Processus GARCH(1,1) : spectre plat (non corrélé) mais volatilité non linéaire."""
    omega, alpha_g, beta_g = 0.05, 0.15, 0.80
    m = n + 300
    z = rng.normal(0.0, 1.0, m)
    x = np.zeros(m)
    s2 = np.full(m, omega / (1.0 - alpha_g - beta_g))
    for i in range(1, m):
        s2[i] = omega + alpha_g * (x[i - 1] ** 2) + beta_g * s2[i - 1]
        x[i] = math.sqrt(s2[i]) * z[i]
    return x[300:]


def _gen_setar(n: int, rng: np.random.Generator) -> np.ndarray:
    """Processus SETAR(2;1,1) : changement de pente stochastique au seuil 0."""
    m = n + 300
    eps = rng.normal(0.0, 1.0, m)
    x = np.zeros(m)
    for i in range(1, m):
        if x[i - 1] <= 0.0:
            x[i] = 0.80 * x[i - 1] + eps[i]
        else:
            x[i] = -0.70 * x[i - 1] + eps[i]
    return x[300:]


FAMILLES: Dict[str, Tuple[str, Callable[[int, np.random.Generator], np.ndarray]]] = {
    "lin_AR1_phi085": ("lineaire_stationnaire", lambda n, r: _gen_ar1(n, 0.85, r)),
    "lin_ARMA11": ("lineaire_stationnaire", lambda n, r: _gen_arma11(n, 0.75, 0.40, r)),
    "lin_bruit_rose": ("lineaire_stationnaire", _gen_bruit_rose),
    "lin_fBm_H05_nonstat": ("lineaire_non_stationnaire", _gen_fbm_h05),
    "nonlin_logistique_r4": ("non_lineaire_deterministe", _gen_logistique),
    "nonlin_henon": ("non_lineaire_deterministe", _gen_henon),
    "nonlin_phase_cubique": ("non_lineaire_deterministe", _gen_chirp_nonlineaire),
    "nonlin_stoch_GARCH11": ("non_lineaire_stochastique", _gen_garch11),
    "nonlin_stoch_SETAR": ("non_lineaire_stochastique", _gen_setar),
}


# ---------------------------------------------------------------------------
# Outils statistiques (Wilson IC95 et seuil Šidák)
# ---------------------------------------------------------------------------

def _wilson_ic95(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    """Intervalle de confiance binomial de Wilson à 95 % pour k succès sur n essais."""
    if n <= 0:
        return None
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    demi = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return [max(0.0, float(centre - demi)), min(1.0, float(centre + demi))]


def _seuil_z_sidak(k_tests: int, alpha: float) -> float:
    """Seuil bilatéral |z| corrigé de Šidák pour k_tests coordonnées au niveau alpha."""
    k_eff = max(1, int(k_tests))
    alpha_indiv = 1.0 - (1.0 - float(alpha)) ** (1.0 / k_eff)
    return float(_NORM.inv_cdf(1.0 - alpha_indiv / 2.0))


def executer_banc(
    monolithe_path: str,
    n_points: int = 300,
    n_replicates: int = 100,
    n_null: int = 99,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """Exécute le banc de falsification C7 vs C8."""
    mod = charger_monolithe(monolithe_path)
    rng = np.random.default_rng(int(seed))
    resultats: Dict[str, Dict[str, Any]] = {}

    compteurs_cat: Dict[str, Dict[str, int]] = {
        cat: {"k_c7": 0, "k_c8": 0, "n": 0}
        for cat in (
            "lineaire_stationnaire",
            "lineaire_non_stationnaire",
            "non_lineaire_deterministe",
            "non_lineaire_stochastique",
        )
    }

    for nom, (nature, gen_fn) in FAMILLES.items():
        dec_c7_mahal = 0
        dec_c8_mahal = 0
        dec_c7_sidak = 0
        dec_c8_sidak = 0
        n_eval_c7 = 0
        n_eval_c8 = 0
        dm_c7_list: List[float] = []
        dm_c8_list: List[float] = []
        cis_mahal_list: List[float] = []

        for rep in range(int(n_replicates)):
            x = gen_fn(int(n_points), rng)
            out = vecteur_tension_invariant(
                mod,
                x,
                n_null=int(n_null),
                null_c7="blanc",
                seed=int(seed) + rep * 97,
            )
            det = out.get("detail_classes") or {}
            geo = out.get("geometrie_invariante") or {}

            p_c7 = geo.get("p_empirique_mahalanobis_C7_loo")
            p_c8 = geo.get("p_empirique_mahalanobis_C8_loo")

            if p_c7 is not None:
                n_eval_c7 += 1
                if float(p_c7) <= float(alpha):
                    dec_c7_mahal += 1
            if p_c8 is not None:
                n_eval_c8 += 1
                if float(p_c8) <= float(alpha):
                    dec_c8_mahal += 1

            # Diagnostic secondaire : max(|z|) avec correction de Šidák
            z_c7 = [
                abs(det[c]["z_invariant"])
                for c in ("C1", "C2", "C3", "C4")
                if det.get(c, {}).get("z_invariant") is not None
            ]
            z_c8 = [
                abs(det[c]["z_invariant"])
                for c in ("C5", "C6")
                if det.get(c, {}).get("z_invariant") is not None
            ]
            if z_c7 and max(z_c7) >= _seuil_z_sidak(len(z_c7), alpha):
                dec_c7_sidak += 1
            if z_c8 and max(z_c8) >= _seuil_z_sidak(len(z_c8), alpha):
                dec_c8_sidak += 1

            if geo.get("distance_mahalanobis_C7_C1aC4") is not None:
                dm_c7_list.append(float(geo["distance_mahalanobis_C7_C1aC4"]))
            if geo.get("distance_mahalanobis_C8_C5aC6") is not None:
                dm_c8_list.append(float(geo["distance_mahalanobis_C8_C5aC6"]))
            if geo.get("ratio_cisaillement_mahalanobis") is not None:
                cis_mahal_list.append(float(geo["ratio_cisaillement_mahalanobis"]))

        taux_c7 = dec_c7_mahal / float(n_eval_c7) if n_eval_c7 > 0 else None
        taux_c8 = dec_c8_mahal / float(n_eval_c8) if n_eval_c8 > 0 else None

        compteurs_cat[nature]["k_c7"] += dec_c7_mahal
        compteurs_cat[nature]["k_c8"] += dec_c8_mahal
        compteurs_cat[nature]["n"] += n_eval_c8

        resultats[nom] = {
            "nature": nature,
            "n_replicates": int(n_replicates),
            "taux_decrochage_C7_mahal_loo": taux_c7,
            "ic95_wilson_C7": _wilson_ic95(dec_c7_mahal, n_eval_c7),
            "taux_decrochage_C8_mahal_loo": taux_c8,
            "ic95_wilson_C8": _wilson_ic95(dec_c8_mahal, n_eval_c8),
            "taux_decrochage_C7_sidak_z": dec_c7_sidak / float(n_replicates),
            "taux_decrochage_C8_sidak_z": dec_c8_sidak / float(n_replicates),
            "d_mahal_C7_mediane": float(np.median(dm_c7_list)) if dm_c7_list else None,
            "d_mahal_C8_mediane": float(np.median(dm_c8_list)) if dm_c8_list else None,
            "ratio_cisaillement_mahal_median": (
                float(np.median(cis_mahal_list)) if cis_mahal_list else None
            ),
        }

    # Agrégations par catégorie avec IC95 de Wilson
    c_lin = compteurs_cat["lineaire_stationnaire"]
    c_nonstat = compteurs_cat["lineaire_non_stationnaire"]
    c_det = compteurs_cat["non_lineaire_deterministe"]
    c_stoch = compteurs_cat["non_lineaire_stochastique"]

    fp_stat = c_lin["k_c8"] / float(c_lin["n"]) if c_lin["n"] > 0 else None
    fp_stat_ic = _wilson_ic95(c_lin["k_c8"], c_lin["n"])

    fp_nonstat = c_nonstat["k_c8"] / float(c_nonstat["n"]) if c_nonstat["n"] > 0 else None
    fp_nonstat_ic = _wilson_ic95(c_nonstat["k_c8"], c_nonstat["n"])

    tp_det = c_det["k_c8"] / float(c_det["n"]) if c_det["n"] > 0 else None
    tp_det_ic = _wilson_ic95(c_det["k_c8"], c_det["n"])

    tp_stoch = c_stoch["k_c8"] / float(c_stoch["n"]) if c_stoch["n"] > 0 else None
    tp_stoch_ic = _wilson_ic95(c_stoch["k_c8"], c_stoch["n"])

    k_nl_tot = c_det["k_c8"] + c_stoch["k_c8"]
    n_nl_tot = c_det["n"] + c_stoch["n"]
    tp_global = k_nl_tot / float(n_nl_tot) if n_nl_tot > 0 else None
    tp_global_ic = _wilson_ic95(k_nl_tot, n_nl_tot)

    # Garde de puissance statistique : aucune confirmation sous 100 réplications/famille
    puissance_suffisante = int(n_replicates) >= 100
    if not puissance_suffisante:
        if (
            fp_stat is not None
            and tp_det is not None
            and fp_stat <= 0.20
            and tp_det >= 0.70
        ):
            statut = "MECANIQUE_VERIFIEE_PUISSANCE_INSUFFISANTE"
        else:
            statut = "SEPARATION_NON_DEMONTREE_PUISSANCE_INSUFFISANTE"
    else:
        fp_ok = fp_stat_ic is not None and fp_stat_ic[1] <= 0.20
        if fp_ok and tp_global is not None and tp_global >= 0.70:
            statut = "SEPARATION_C7_C8_CONFIRMEE_SUR_BANC"
        elif fp_ok and tp_det is not None and tp_det >= 0.70:
            statut = "SEPARATION_C7_C8_CONFIRMEE_DETERMINISTE_SEULEMENT"
        elif fp_stat is not None and tp_global is not None and tp_global > fp_stat + 0.20:
            statut = "SEPARATION_C7_C8_PARTIELLE"
        else:
            statut = "SEPARATION_C7_C8_NON_DEMONTREE"

    return {
        "statut": statut,
        "puissance_suffisante_ge_100": puissance_suffisante,
        "parametres": {
            "n_points": int(n_points),
            "n_replicates": int(n_replicates),
            "n_null": int(n_null),
            "alpha": float(alpha),
            "regle_principale": "p_empirique_mahalanobis_sous_espace_loo <= alpha",
            "regle_secondaire": "max(|z|) >= seuil_sidak(k, alpha)",
            "seed": int(seed),
        },
        "synthese": {
            "taux_faux_positifs_C8_lineaire_stationnaire": fp_stat,
            "ic95_wilson_fp_lineaire_stationnaire": fp_stat_ic,
            "taux_decrochage_C8_lineaire_non_stationnaire_fBm": fp_nonstat,
            "ic95_wilson_lineaire_non_stationnaire": fp_nonstat_ic,
            "taux_detection_C8_non_lineaire_deterministe": tp_det,
            "ic95_wilson_tp_deterministe": tp_det_ic,
            "taux_detection_C8_non_lineaire_stochastique": tp_stoch,
            "ic95_wilson_tp_stochastique": tp_stoch_ic,
            "taux_detection_C8_non_lineaire_global": tp_global,
            "ic95_wilson_tp_global": tp_global_ic,
            "ecart_separation_C8_global": (
                float(tp_global - fp_stat)
                if (tp_global is not None and fp_stat is not None)
                else None
            ),
        },
        "par_famille": resultats,
        "note": (
            "Audit empirique des représentants non spectraux de C5-C6 (LevinaBickel, "
            "SampleEn) face à C1-C4 sous C7 (bruit blanc) vs C8 (IAAFT). "
            "fBm H=0.5 (non stationnaire) est isolé pour ne pas confondre les "
            "artefacts FFT d'IAAFT avec un faux positif stationnaire. "
            "Valide uniquement sur les familles testées, aucune universalité revendiquée."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Banc de falsification C7 vs C8 (v2)")
    ap.add_argument("--monolithe", default="Monolithe_2.17.0_Theoreme_TLog.py")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-replicates", type=int, default=100)
    ap.add_argument("--n-null", type=int, default=99)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Mode rapide de vérification mécanique (n_replicates=10, n_null=99 ; "
             "statut plafonné à MECANIQUE_VERIFIEE_PUISSANCE_INSUFFISANTE)",
    )
    ap.add_argument("--output")
    q = ap.parse_args()

    n_rep = 10 if q.quick else q.n_replicates
    n_null = 99 if q.quick else q.n_null

    out = executer_banc(
        q.monolithe,
        n_points=q.n_points,
        n_replicates=n_rep,
        n_null=n_null,
        alpha=q.alpha,
        seed=q.seed,
    )
    texte = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if q.output:
        pathlib.Path(q.output).write_text(texte, encoding="utf-8")
    else:
        sys.stdout.write(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())