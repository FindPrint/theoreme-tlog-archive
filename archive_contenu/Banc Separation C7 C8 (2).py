#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Banc de falsification durci pour la séparation empirique C7 vs C8 (v2.1).

Évalue côte à côte, sur les MÊMES trajectoires synthétiques et les MÊMES
tirages nuls C7/C8 :
  - Configuration A (`canonique_6`) : les 6 représentants canoniques stricts
    (C1..C4 sous C7 ; C5=LevinaBickel, C6=SampleEn sous C8) avec polarité
    théorique a priori (C1,C4:+1 ; C2,C3,C5,C6:-1).
  - Configuration B (`volatilite_c8_7`) : les mêmes 6 représentants plus le
    champ orienté volatilité `C6_vol = lag1(|x - x_bar|)` (polarité +1) dans C8.

Améliorations v2.1 :
  1. Import résilient (fonctionne avec `metrique_vecteur_tension.py` ou
     `Metrique Vecteur Tension.py` si renommé au téléchargement).
  2. Compteurs de catégorie séparés (`n_c7` et `n_c8`) + taux C7 agrégés.
  3. Exécution parallélisable par famille (`--workers`) avec graines
     déterministes par famille (reproductibilité stricte indépendante de
     `--workers`).
  4. Puissance par défaut : `n_replicates=100`, `n_null=99` ; mode `--quick`
     plafonné sous le seuil de confirmation statistique.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import pathlib
import sys
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def _importer_metrique():
    """Importe metrique_vecteur_tension même si renommé avec espaces."""
    try:
        import metrique_vecteur_tension as mvt  # type: ignore

        return mvt
    except ModuleNotFoundError:
        for alt in (
            "Metrique Vecteur Tension.py",
            "Métrique invariante du Vecteur de Tension (espace nul C7_C8).py",
        ):
            p = _HERE / alt
            if p.exists():
                spec = importlib.util.spec_from_file_location("metrique_vecteur_tension", str(p))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
        raise


_MVT = _importer_metrique()
charger_monolithe = _MVT.charger_monolithe
vecteur_tension_comparatif = _MVT.vecteur_tension_comparatif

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
    """Processus GARCH(1,1) : spectre plat mais clustering de volatilité."""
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


def _wilson_ic95(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    demi = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return [max(0.0, float(centre - demi)), min(1.0, float(centre + demi))]


def _seuil_z_sidak(k_tests: int, alpha: float) -> float:
    k_eff = max(1, int(k_tests))
    alpha_indiv = 1.0 - (1.0 - float(alpha)) ** (1.0 / k_eff)
    return float(_NORM.inv_cdf(1.0 - alpha_indiv / 2.0))


def _evaluer_famille_worker(args: Tuple[str, int, str, int, int, int, float, int]) -> Tuple[str, Dict[str, Any]]:
    """Exécute toutes les réplications d'une famille (appariement canonique vs volatilité)."""
    nom, fam_idx, monolithe_path, n_points, n_replicates, n_null, alpha, seed = args
    nature, gen_fn = FAMILLES[nom]
    mod = charger_monolithe(monolithe_path)
    # Graine déterministe propre à chaque famille (indépendante de --workers)
    rng_fam = np.random.default_rng(int(seed) + fam_idx * 100003)

    acc: Dict[str, Dict[str, Any]] = {}
    for cfg in ("canonique_6", "volatilite_c8_7"):
        acc[cfg] = {
            "dec_c7_mahal": 0,
            "dec_c8_mahal": 0,
            "dec_c7_sidak": 0,
            "dec_c8_sidak": 0,
            "n_eval_c7": 0,
            "n_eval_c8": 0,
            "dm_c7": [],
            "dm_c8": [],
            "cis_mahal": [],
            "dec_mahal": [],
        }

    for rep in range(int(n_replicates)):
        x = gen_fn(int(n_points), rng_fam)
        pair = vecteur_tension_comparatif(
            mod,
            x,
            n_null=int(n_null),
            null_c7="blanc",
            seed=int(seed) + fam_idx * 10007 + rep * 97,
            orienter_polarite=True,
        )
        for cfg in ("canonique_6", "volatilite_c8_7"):
            out = pair[cfg]
            det = out.get("detail_classes") or {}
            geo = out.get("geometrie_invariante") or {}
            a = acc[cfg]

            p_c7 = geo.get("p_empirique_mahalanobis_C7_loo")
            p_c8 = geo.get("p_empirique_mahalanobis_C8_loo")
            if p_c7 is not None:
                a["n_eval_c7"] += 1
                if float(p_c7) <= float(alpha):
                    a["dec_c7_mahal"] += 1
            if p_c8 is not None:
                a["n_eval_c8"] += 1
                if float(p_c8) <= float(alpha):
                    a["dec_c8_mahal"] += 1

            c8_keys = ("C5", "C6") if cfg == "canonique_6" else ("C5", "C6", "C6_vol")
            z_c7 = [
                abs(det[c]["z_invariant"])
                for c in ("C1", "C2", "C3", "C4")
                if det.get(c, {}).get("z_invariant") is not None
            ]
            z_c8 = [
                abs(det[c]["z_invariant"])
                for c in c8_keys
                if det.get(c, {}).get("z_invariant") is not None
            ]
            if z_c7 and max(z_c7) >= _seuil_z_sidak(len(z_c7), alpha):
                a["dec_c7_sidak"] += 1
            if z_c8 and max(z_c8) >= _seuil_z_sidak(len(z_c8), alpha):
                a["dec_c8_sidak"] += 1

            if geo.get("distance_mahalanobis_C7_C1aC4") is not None:
                a["dm_c7"].append(float(geo["distance_mahalanobis_C7_C1aC4"]))
            if geo.get("distance_mahalanobis_C8") is not None:
                a["dm_c8"].append(float(geo["distance_mahalanobis_C8"]))
            if geo.get("ratio_cisaillement_mahalanobis") is not None:
                a["cis_mahal"].append(float(geo["ratio_cisaillement_mahalanobis"]))
            if geo.get("decalage_global_mahalanobis") is not None:
                a["dec_mahal"].append(float(geo["decalage_global_mahalanobis"]))

    out_fam: Dict[str, Any] = {}
    for cfg in ("canonique_6", "volatilite_c8_7"):
        a = acc[cfg]
        n7 = a["n_eval_c7"]
        n8 = a["n_eval_c8"]
        out_fam[cfg] = {
            "nature": nature,
            "n_replicates": int(n_replicates),
            "n_eval_c7": int(n7),
            "n_eval_c8": int(n8),
            "k_c7_mahal": int(a["dec_c7_mahal"]),
            "k_c8_mahal": int(a["dec_c8_mahal"]),
            "taux_decrochage_C7_mahal_loo": a["dec_c7_mahal"] / float(n7) if n7 > 0 else None,
            "ic95_wilson_C7": _wilson_ic95(a["dec_c7_mahal"], n7),
            "taux_decrochage_C8_mahal_loo": a["dec_c8_mahal"] / float(n8) if n8 > 0 else None,
            "ic95_wilson_C8": _wilson_ic95(a["dec_c8_mahal"], n8),
            "taux_decrochage_C7_sidak_z": a["dec_c7_sidak"] / float(n_replicates),
            "taux_decrochage_C8_sidak_z": a["dec_c8_sidak"] / float(n_replicates),
            "d_mahal_C7_mediane": float(np.median(a["dm_c7"])) if a["dm_c7"] else None,
            "d_mahal_C8_mediane": float(np.median(a["dm_c8"])) if a["dm_c8"] else None,
            "decalage_global_mahal_median": float(np.median(a["dec_mahal"])) if a["dec_mahal"] else None,
            "ratio_cisaillement_mahal_median": float(np.median(a["cis_mahal"])) if a["cis_mahal"] else None,
        }
    return nom, out_fam


def _synthetiser_configuration(
    cfg_nom: str,
    par_famille: Dict[str, Dict[str, Any]],
    n_points: int,
    n_replicates: int,
    n_null: int,
    alpha: float,
    seed: int,
) -> Dict[str, Any]:
    """Calcule la synthèse par catégorie (avec n_c7 et n_c8 séparés) et le statut."""
    compteurs: Dict[str, Dict[str, int]] = {
        cat: {"k_c7": 0, "n_c7": 0, "k_c8": 0, "n_c8": 0}
        for cat in (
            "lineaire_stationnaire",
            "lineaire_non_stationnaire",
            "non_lineaire_deterministe",
            "non_lineaire_stochastique",
        )
    }

    for v in par_famille.values():
        cat = v["nature"]
        compteurs[cat]["k_c7"] += int(v["k_c7_mahal"])
        compteurs[cat]["n_c7"] += int(v["n_eval_c7"])
        compteurs[cat]["k_c8"] += int(v["k_c8_mahal"])
        compteurs[cat]["n_c8"] += int(v["n_eval_c8"])

    c_lin = compteurs["lineaire_stationnaire"]
    c_nonstat = compteurs["lineaire_non_stationnaire"]
    c_det = compteurs["non_lineaire_deterministe"]
    c_stoch = compteurs["non_lineaire_stochastique"]

    tp_c7_lin = c_lin["k_c7"] / float(c_lin["n_c7"]) if c_lin["n_c7"] > 0 else None
    tp_c7_lin_ic = _wilson_ic95(c_lin["k_c7"], c_lin["n_c7"])

    fp_stat = c_lin["k_c8"] / float(c_lin["n_c8"]) if c_lin["n_c8"] > 0 else None
    fp_stat_ic = _wilson_ic95(c_lin["k_c8"], c_lin["n_c8"])

    fp_nonstat = c_nonstat["k_c8"] / float(c_nonstat["n_c8"]) if c_nonstat["n_c8"] > 0 else None
    fp_nonstat_ic = _wilson_ic95(c_nonstat["k_c8"], c_nonstat["n_c8"])

    tp_det = c_det["k_c8"] / float(c_det["n_c8"]) if c_det["n_c8"] > 0 else None
    tp_det_ic = _wilson_ic95(c_det["k_c8"], c_det["n_c8"])

    tp_stoch = c_stoch["k_c8"] / float(c_stoch["n_c8"]) if c_stoch["n_c8"] > 0 else None
    tp_stoch_ic = _wilson_ic95(c_stoch["k_c8"], c_stoch["n_c8"])

    k_nl = c_det["k_c8"] + c_stoch["k_c8"]
    n_nl = c_det["n_c8"] + c_stoch["n_c8"]
    tp_global = k_nl / float(n_nl) if n_nl > 0 else None
    tp_global_ic = _wilson_ic95(k_nl, n_nl)

    puissance_ok = int(n_replicates) >= 100
    if not puissance_ok:
        if fp_stat is not None and tp_det is not None and fp_stat <= 0.20 and tp_det >= 0.70:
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
        "configuration": cfg_nom,
        "statut": statut,
        "puissance_suffisante_ge_100": puissance_ok,
        "synthese": {
            "taux_detection_C7_lineaire_stationnaire": tp_c7_lin,
            "ic95_wilson_C7_lineaire_stationnaire": tp_c7_lin_ic,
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
        "par_famille": par_famille,
    }


def executer_banc_comparatif(
    monolithe_path: str,
    n_points: int = 300,
    n_replicates: int = 100,
    n_null: int = 99,
    alpha: float = 0.05,
    seed: int = 20261231,
    workers: int = 1,
) -> Dict[str, Any]:
    """Exécute le banc comparatif apparié (canonique_6 vs volatilite_c8_7)."""
    noms = list(FAMILLES.keys())
    taches = [
        (nom, idx + 1, monolithe_path, n_points, n_replicates, n_null, alpha, seed)
        for idx, nom in enumerate(noms)
    ]

    brut_par_famille: Dict[str, Dict[str, Any]] = {}
    if int(workers) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for nom, res_fam in ex.map(_evaluer_famille_worker, taches):
                brut_par_famille[nom] = res_fam
    else:
        for t in taches:
            nom, res_fam = _evaluer_famille_worker(t)
            brut_par_famille[nom] = res_fam

    pf_canon = {nom: brut_par_famille[nom]["canonique_6"] for nom in noms}
    pf_vol = {nom: brut_par_famille[nom]["volatilite_c8_7"] for nom in noms}

    s_canon = _synthetiser_configuration(
        "canonique_6", pf_canon, n_points, n_replicates, n_null, alpha, seed
    )
    s_vol = _synthetiser_configuration(
        "volatilite_c8_7", pf_vol, n_points, n_replicates, n_null, alpha, seed
    )

    tableau_comparatif = {}
    for nom in noms:
        c6 = pf_canon[nom]
        c7v = pf_vol[nom]
        tableau_comparatif[nom] = {
            "nature": c6["nature"],
            "C8_canonique_6": c6["taux_decrochage_C8_mahal_loo"],
            "IC95_canonique_6": c6["ic95_wilson_C8"],
            "C8_volatilite_7": c7v["taux_decrochage_C8_mahal_loo"],
            "IC95_volatilite_7": c7v["ic95_wilson_C8"],
            "delta_C8_vol_moins_canon": (
                float(c7v["taux_decrochage_C8_mahal_loo"] - c6["taux_decrochage_C8_mahal_loo"])
                if (
                    c7v["taux_decrochage_C8_mahal_loo"] is not None
                    and c6["taux_decrochage_C8_mahal_loo"] is not None
                )
                else None
            ),
        }

    return {
        "mode": "comparatif_apparie_cote_a_cote",
        "parametres": {
            "n_points": int(n_points),
            "n_replicates": int(n_replicates),
            "n_null": int(n_null),
            "alpha": float(alpha),
            "polarite_a_priori": "C1:+1, C2:-1, C3:-1, C4:+1, C5:-1, C6:-1, C6_vol:+1",
            "champ_volatilite_c8": "lag1(|x - mean(x)|) contre IAAFT",
            "regle_principale": "p_empirique_mahalanobis_sous_espace_loo <= alpha",
            "regle_secondaire": "max(|z|) >= seuil_sidak(k, alpha)",
            "seed": int(seed),
        },
        "comparaison_cote_a_cote": {
            "statut_canonique_6": s_canon["statut"],
            "statut_volatilite_c8_7": s_vol["statut"],
            "fp_lineaire_stationnaire_canonique_6": s_canon["synthese"]["taux_faux_positifs_C8_lineaire_stationnaire"],
            "fp_lineaire_stationnaire_volatilite_7": s_vol["synthese"]["taux_faux_positifs_C8_lineaire_stationnaire"],
            "tp_deterministe_canonique_6": s_canon["synthese"]["taux_detection_C8_non_lineaire_deterministe"],
            "tp_deterministe_volatilite_7": s_vol["synthese"]["taux_detection_C8_non_lineaire_deterministe"],
            "tp_stochastique_canonique_6": s_canon["synthese"]["taux_detection_C8_non_lineaire_stochastique"],
            "tp_stochastique_volatilite_7": s_vol["synthese"]["taux_detection_C8_non_lineaire_stochastique"],
            "tp_global_canonique_6": s_canon["synthese"]["taux_detection_C8_non_lineaire_global"],
            "tp_global_volatilite_7": s_vol["synthese"]["taux_detection_C8_non_lineaire_global"],
            "par_famille": tableau_comparatif,
        },
        "canonique_6": s_canon,
        "volatilite_c8_7": s_vol,
        "note": (
            "Comparaison appariée sur les mêmes trajectoires et les mêmes tirages "
            "nuls C7/C8 entre les 6 représentants canoniques stricts et l'ajout du "
            "champ de volatilité C6_vol = lag1(|x - x_bar|) dans C8. "
            "Valide uniquement sur les familles testées, aucune universalité revendiquée."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Banc de falsification C7 vs C8 (v2.1 comparatif)")
    ap.add_argument("--monolithe", default="Monolithe_2.17.0_Theoreme_TLog.py")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-replicates", type=int, default=100)
    ap.add_argument("--n-null", type=int, default=99)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Mode rapide (n_replicates=10, n_null=99 ; statut plafonné)",
    )
    ap.add_argument("--output")
    q = ap.parse_args()

    n_rep = 10 if q.quick else q.n_replicates
    n_null = 99 if q.quick else q.n_null

    out = executer_banc_comparatif(
        q.monolithe,
        n_points=q.n_points,
        n_replicates=n_rep,
        n_null=n_null,
        alpha=q.alpha,
        seed=q.seed,
        workers=q.workers,
    )
    texte = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if q.output:
        pathlib.Path(q.output).write_text(texte, encoding="utf-8")
    else:
        sys.stdout.write(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())