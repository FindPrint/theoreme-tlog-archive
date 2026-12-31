#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Métrique invariante du Vecteur de Tension dans l'espace nul C7/C8.

Corrige l'hétérogénéité des unités de C1-C6 en projetant chaque représentant
de classe sur son score normal calibré par rang contre son nul de référence :
  - C1..C4 : référence C7 (bruit blanc par défaut, ou nul C7 déclaré) ;
  - C5..C6 : référence C8 (IAAFT seul, spectre et marginales préservés).

Dans cet espace sans dimension, invariant par toute transformation monotone
de chaque estimateur :
  - l'origine z = 0 représente rigoureusement le système au repos (le nul) ;
  - la covariance empirique régularisée (shrinkage de Ledoit-Wolf simplifié
    vers la diagonale) sur les tirages nuls définit une distance de
    Mahalanobis d_M(z) qui corrige les redondances entre classes ;
  - la norme se décompose en décalage global (projection sur le vecteur 1)
    et cisaillement inter-classes (composante orthogonale, mesure géométrique
    de la non-convergence).

S'appuie directement sur Monolithe_2.17.0_Theoreme_TLog.py par import Python.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_NORM = NormalDist()

# Représentants canoniques par classe (un par classe, jamais moyennés en amont)
REPRESENTANTS_C1_C6: Tuple[Tuple[str, str, str], ...] = (
    ("C1", "score_confinement", "C7"),
    ("C2", "Higuchi", "C7"),
    ("C3", "TwoNN", "C7"),
    ("C4", "lag1", "C7"),
    ("C5", "LevinaBickel", "C8"),
    ("C6", "SampleEn", "C8"),
)


def charger_monolithe(chemin: str = "Monolithe_2.17.0_Theoreme_TLog.py"):
    """Importe dynamiquement le monolithe sans modifier son code source."""
    p = pathlib.Path(chemin).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Monolithe introuvable : {p}")
    spec = importlib.util.spec_from_file_location("tlog_monolithe", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossible de charger le module : {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extraire_vecteur_brut(mod, x: np.ndarray) -> Dict[str, Optional[float]]:
    """Extrait les 6 représentants bruts C1..C6 d'une série 1D."""
    x = np.asarray(x, dtype=float).ravel()
    c1 = mod.c1_confinement(x)
    c4 = mod.c4_ralentissement(x)
    batt = mod.batterie_champs(x)

    def _f(v: Any) -> Optional[float]:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
        return None

    score_c1 = None
    m1 = _f(c1.get("moins_log_ratio_ecart_type"))
    m2 = _f(c1.get("moins_log_ratio_etendue"))
    if m1 is not None and m2 is not None:
        score_c1 = 0.5 * (m1 + m2)

    return {
        "C1": score_c1,
        "C2": _f(batt.get("Higuchi")),
        "C3": _f(batt.get("TwoNN")),
        "C4": _f(c4.get("lag1")),
        "C5": _f(batt.get("LevinaBickel")),
        "C6": _f(batt.get("SampleEn")),
    }


def _score_normal_rang(val: float, refs: np.ndarray) -> float:
    """Projection invariante monotone z = Phi^{-1}(F_hat(val)) avec lissage de Blom."""
    n = len(refs)
    rang = float(np.sum(refs < val) + 0.5 * np.sum(refs == val))
    # Probabilité empirique bornée dans (0, 1) pour éviter +/- inf
    p = (rang + 0.5) / (n + 1.0)
    p = min(max(p, 1.0 / (2.0 * (n + 1.0))), 1.0 - 1.0 / (2.0 * (n + 1.0)))
    return float(_NORM.inv_cdf(p))


def _matrice_covariance_regularisee(Z_null: np.ndarray,
                                    shrinkage: float = 0.20) -> np.ndarray:
    """Covariance empirique sur les nuls, rétractée vers I pour inversibilité."""
    k = Z_null.shape[1]
    if Z_null.shape[0] <= k + 1:
        return np.eye(k, dtype=float)
    cov = np.cov(Z_null, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    lam = float(np.clip(shrinkage, 0.0, 1.0))
    # Rétraction vers la diagonale unitaire (les marginales sont déjà N(0,1))
    return (1.0 - lam) * cov + lam * np.eye(k, dtype=float)


def vecteur_tension_invariant(
    mod,
    x: np.ndarray,
    n_null: int = 40,
    null_c7: str = "blanc",
    shrinkage: float = 0.20,
    seed: int = 0,
) -> Dict[str, Any]:
    """Calcule le Vecteur de Tension calibré dans l'espace nul C7/C8.

    Paramètres
    ----------
    mod : module Monolithe_2.17.0_Theoreme_TLog chargé
    x : série 1D finie (>= 40 points)
    n_null : nombre de tirages par famille nulle (C7 et C8)
    null_c7 : nul de référence pour C1-C4 ('blanc', 'fbm_h05', 'blocs', 'residus')
    shrinkage : coefficient de régularisation de Sigma_nul vers I
    seed : graine déterministe
    """
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 40 or not np.isfinite(x).all():
        raise ValueError("Série 1D finie >= 40 points requise.")
    if n_null < 10:
        raise ValueError("n_null >= 10 requis pour calibrer l'espace nul.")

    brut = extraire_vecteur_brut(mod, x)
    rng_c7 = np.random.default_rng(int(seed) + 101)
    rng_c8 = np.random.default_rng(int(seed) + 202)

    tirages_c7 = [extraire_vecteur_brut(mod, mod.serie_nulle(x, null_c7, rng_c7))
                  for _ in range(int(n_null))]
    tirages_c8 = [extraire_vecteur_brut(mod, mod.serie_nulle(x, "iaaft", rng_c8))
                  for _ in range(int(n_null))]

    classes_actives: List[str] = []
    z_obs: List[float] = []
    z_null_cols: List[np.ndarray] = []
    detail_classes: Dict[str, Any] = {}

    for cls, champ, ref_fam in REPRESENTANTS_C1_C6:
        val_obs = brut.get(cls)
        source_null = tirages_c7 if ref_fam == "C7" else tirages_c8
        vals_null = np.array(
            [t[cls] for t in source_null if t.get(cls) is not None],
            dtype=float,
        )
        if val_obs is None or len(vals_null) < max(8, int(n_null) // 2):
            detail_classes[cls] = {
                "champ": champ,
                "reference_nulle": f"{ref_fam}:{null_c7 if ref_fam == 'C7' else 'iaaft'}",
                "brut": val_obs,
                "z_invariant": None,
                "n_nuls_valides": int(len(vals_null)),
                "statut": "NON_EVALUABLE",
            }
            continue

        z_val = _score_normal_rang(val_obs, vals_null)
        # Scores normaux des tirages nuls eux-mêmes (pour la covariance Sigma_nul)
        z_col = np.array(
            [_score_normal_rang(v, vals_null) for v in vals_null[:int(n_null)]],
            dtype=float,
        )
        classes_actives.append(cls)
        z_obs.append(z_val)
        z_null_cols.append(z_col)
        detail_classes[cls] = {
            "champ": champ,
            "reference_nulle": f"{ref_fam}:{null_c7 if ref_fam == 'C7' else 'iaaft'}",
            "brut": val_obs,
            "z_invariant": z_val,
            "n_nuls_valides": int(len(vals_null)),
            "statut": "CALIBRE",
        }

    if len(classes_actives) < 2:
        return {
            "statut": "NON_EVALUABLE",
            "raison": "Moins de 2 classes calibrables dans l'espace nul.",
            "detail_classes": detail_classes,
            "verdict_regime": None,
        }

    # Aligner la longueur des colonnes nulles pour estimer Sigma_nul
    m_min = min(len(c) for c in z_null_cols)
    Z_null = np.column_stack([c[:m_min] for c in z_null_cols])
    z_vec = np.asarray(z_obs, dtype=float)
    k = len(z_vec)

    sigma = _matrice_covariance_regularisee(Z_null, shrinkage=shrinkage)
    sigma_inv = np.linalg.inv(sigma)

    # Distance de Mahalanobis du vecteur observé par rapport à l'origine nulle 0
    d_mahal = float(math.sqrt(max(0.0, float(z_vec @ sigma_inv @ z_vec))))
    # Distribution nulle de référence de d_M sur les tirages nuls
    d_mahal_null = np.sqrt(
        np.maximum(0.0, np.einsum("ij,jk,ik->i", Z_null, sigma_inv, Z_null))
    )
    p_mahal = float((1 + np.sum(d_mahal_null >= d_mahal)) / (1 + len(d_mahal_null)))

    # Décomposition orthogonale en espace blanchi (ou euclidien calibré) :
    #   norme^2 = décalage_global^2 + cisaillement_inter_classes^2
    norme_l2 = float(np.linalg.norm(z_vec))
    decalage_global = float(abs(np.mean(z_vec)) * math.sqrt(k))
    cisaillement = float(math.sqrt(max(0.0, norme_l2 ** 2 - decalage_global ** 2)))
    ratio_cisaillement = float(cisaillement / norme_l2) if norme_l2 > 1e-12 else 0.0

    # Décomposition C7 (C1-C4) vs C8 (C5-C6) séparée
    idx_c7 = [i for i, c in enumerate(classes_actives) if c in ("C1", "C2", "C3", "C4")]
    idx_c8 = [i for i, c in enumerate(classes_actives) if c in ("C5", "C6")]
    norme_c7 = float(np.linalg.norm(z_vec[idx_c7])) if idx_c7 else None
    norme_c8 = float(np.linalg.norm(z_vec[idx_c8])) if idx_c8 else None

    return {
        "statut": "CALIBRE_ESPACE_NUL",
        "parametres": {
            "n_null": int(n_null),
            "null_c7": null_c7,
            "null_c8": "iaaft",
            "shrinkage": float(shrinkage),
            "seed": int(seed),
        },
        "classes_actives": classes_actives,
        "detail_classes": detail_classes,
        "geometrie_invariante": {
            "distance_mahalanobis": d_mahal,
            "p_empirique_mahalanobis": p_mahal,
            "norme_l2_calibree": norme_l2,
            "decalage_global": decalage_global,
            "cisaillement_inter_classes": cisaillement,
            "ratio_cisaillement": ratio_cisaillement,
            "norme_sous_espace_C7_C1aC4": norme_c7,
            "norme_sous_espace_C8_C5aC6": norme_c8,
            "conditionnement_sigma_nul": float(np.linalg.cond(sigma)),
        },
        "verdict_regime": None,
        "note": (
            "Coordonnées sans dimension z_i = Phi^{-1}(F_nul(x_i)), "
            "invariantes par transformation monotone ; origine 0 = nul ; "
            "descriptif seulement, jamais verdict de régime."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Métrique invariante du Vecteur de Tension (espace nul C7/C8)"
    )
    ap.add_argument("--monolithe", default="Monolithe_2.17.0_Theoreme_TLog.py")
    ap.add_argument("--input", required=True, help="CSV contenant la série")
    ap.add_argument("--column", help="Colonne à analyser")
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--null-c7", default="blanc",
                    choices=("blanc", "fbm_h05", "blocs", "residus"))
    ap.add_argument("--shrinkage", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output")
    q = ap.parse_args()

    mod = charger_monolithe(q.monolithe)
    header, mat = mod.charger_tableau(q.input)
    col = q.column or (header[1] if len(header) > 1 and header[0] in ("t", "step", "index") else header[0])
    x = mat[:, header.index(col)]
    res = vecteur_tension_invariant(
        mod, x, n_null=q.n_null, null_c7=q.null_c7,
        shrinkage=q.shrinkage, seed=q.seed,
    )
    res["source"] = q.input
    res["colonne"] = col
    texte = json.dumps(mod.nettoyer_json(res), ensure_ascii=False, indent=2) + "\n"
    if q.output:
        pathlib.Path(q.output).write_text(texte, encoding="utf-8")
    else:
        sys.stdout.write(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())