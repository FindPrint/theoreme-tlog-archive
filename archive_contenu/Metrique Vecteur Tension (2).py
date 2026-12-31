#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Métrique invariante du Vecteur de Tension dans l'espace nul C7/C8 (v2.1).

Projette chaque représentant de classe C1..C6 (plus en option C6_vol orienté
volatilité) sur son score normal calibré par rang contre son nul de référence :
  - C1..C4 : référence C7 (bruit blanc par défaut, ou nul C7 déclaré) ;
  - C5..C6 (+ C6_vol optionnel) : référence C8 (IAAFT, spectre et marginales
    préservés).

Convention de polarité théorique a priori (fixée hors données) :
  Chaque coordonnée z_i est orientée par s_i in {+1, -1} afin que z_i > 0
  corresponde uniformément à « plus de structure / régularité que le nul » :
    - C1 (score_confinement)    : +1  (plus confiné => valeur plus haute)
    - C2 (Higuchi)              : -1  (plus lisse/structuré => FD plus basse)
    - C3 (TwoNN)                : -1  (plus structuré => dim. intrinsèque plus basse)
    - C4 (lag1)                 : +1  (plus persistant => autocorrélation plus haute)
    - C5 (LevinaBickel)         : -1  (plus structuré => dim. locale plus basse)
    - C6 (SampleEn)             : -1  (plus prédictible => entropie plus basse)
    - C6_vol (lag1(|x - x_bar|)): +1  (clustering de volatilité => lag1(|x|) plus haut)

Propriété géométrique : d_M, p_Mahal_LOO, d_{M,C7} et d_{M,C8} sont strictement
invariants par changement de signe ; seule la décomposition orthogonale entre
décalage global (projection sur 1) et cisaillement devient directionnellement
cohérente.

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
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_NORM = NormalDist()

# (classe, nom_champ, bloc_nul, polarite_a_priori)
REPRESENTANTS_C1_C6: Tuple[Tuple[str, str, str, int], ...] = (
    ("C1", "score_confinement", "C7", +1),
    ("C2", "Higuchi", "C7", -1),
    ("C3", "TwoNN", "C7", -1),
    ("C4", "lag1", "C7", +1),
    ("C5", "LevinaBickel", "C8", -1),
    ("C6", "SampleEn", "C8", -1),
)

REPRESENTANT_VOLATILITE_C8: Tuple[str, str, str, int] = (
    "C6_vol",
    "lag1_abs_volatilite",
    "C8",
    +1,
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


def _fini_ou_none(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return float(v)
    return None


def _safe_eval(fn: Callable[[], Any]) -> Optional[float]:
    try:
        return _fini_ou_none(fn())
    except Exception:
        return None


def extraire_vecteur_brut(
    mod,
    x: np.ndarray,
    bloc: str = "all",
    inclure_volatilite_c8: bool = False,
) -> Dict[str, Optional[float]]:
    """Extrait les représentants bruts C1..C6 (et optionnellement C6_vol).

    Paramètre `bloc` :
      - 'all' : extrait C1..C6 (+ C6_vol si demandé) ;
      - 'C7'  : extrait uniquement C1..C4 ;
      - 'C8'  : extrait uniquement C5..C6 (+ C6_vol si demandé).
    """
    x = np.asarray(x, dtype=float).ravel()
    res: Dict[str, Optional[float]] = {}

    if bloc in ("all", "C7"):
        c1 = mod.c1_confinement(x)
        c4 = mod.c4_ralentissement(x)
        m1 = _fini_ou_none(c1.get("moins_log_ratio_ecart_type"))
        m2 = _fini_ou_none(c1.get("moins_log_ratio_etendue"))
        res["C1"] = 0.5 * (m1 + m2) if (m1 is not None and m2 is not None) else None
        if hasattr(mod, "higuchi_fd") and hasattr(mod, "two_nn_series"):
            res["C2"] = _safe_eval(lambda: mod.higuchi_fd(x))
            res["C3"] = _safe_eval(lambda: mod.two_nn_series(x))
        else:
            batt = mod.batterie_champs(x)
            res["C2"] = _fini_ou_none(batt.get("Higuchi"))
            res["C3"] = _fini_ou_none(batt.get("TwoNN"))
        res["C4"] = _fini_ou_none(c4.get("lag1"))

    if bloc in ("all", "C8"):
        if hasattr(mod, "levina_bickel_series") and hasattr(mod, "sample_entropy"):
            res["C5"] = _safe_eval(lambda: mod.levina_bickel_series(x))
            res["C6"] = _safe_eval(lambda: mod.sample_entropy(x))
        else:
            batt = mod.batterie_champs(x)
            res["C5"] = _fini_ou_none(batt.get("LevinaBickel"))
            res["C6"] = _fini_ou_none(batt.get("SampleEn"))
        if inclure_volatilite_c8:
            x_abs = np.abs(x - float(np.mean(x)))
            res["C6_vol"] = _safe_eval(lambda: mod.c4_ralentissement(x_abs).get("lag1"))

    return res


def _score_normal_rang(val: float, refs: np.ndarray) -> float:
    """Projection invariante monotone z = Phi^{-1}(F_hat(val)) (lissage de Blom)."""
    n = len(refs)
    rang = float(np.sum(refs < val) + 0.5 * np.sum(refs == val))
    p = (rang + 0.5) / (n + 1.0)
    p = min(max(p, 1.0 / (2.0 * (n + 1.0))), 1.0 - 1.0 / (2.0 * (n + 1.0)))
    return float(_NORM.inv_cdf(p))


def _scores_normaux_rang_loo(vals_null: np.ndarray) -> np.ndarray:
    """Scores normaux leave-one-out des tirages nuls (sans auto-inclusion)."""
    n = len(vals_null)
    if n < 2:
        return np.zeros(n, dtype=float)
    z = np.empty(n, dtype=float)
    lo = 1.0 / (2.0 * n)
    hi = 1.0 - lo
    for j in range(n):
        v = float(vals_null[j])
        n_lt = float(np.sum(vals_null < v))
        n_eq = float(np.sum(vals_null == v) - 1)
        rang = n_lt + 0.5 * max(0.0, n_eq)
        p = min(max((rang + 0.5) / float(n), lo), hi)
        z[j] = _NORM.inv_cdf(p)
    return z


def _matrice_covariance_regularisee(
    Z_block: np.ndarray,
    shrinkage: float = 0.20,
) -> np.ndarray:
    """Covariance empirique sur un bloc nul, rétractée vers I pour inversibilité."""
    k = Z_block.shape[1]
    if k == 0:
        return np.zeros((0, 0), dtype=float)
    if Z_block.shape[0] <= k + 1:
        return np.eye(k, dtype=float)
    cov = np.cov(Z_block, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    lam = float(np.clip(shrinkage, 0.0, 1.0))
    return (1.0 - lam) * cov + lam * np.eye(k, dtype=float)


def _distances_mahalanobis_loo(
    Z_block: np.ndarray,
    shrinkage: float = 0.20,
) -> np.ndarray:
    """Distances de Mahalanobis leave-one-out des tirages nuls d'un bloc."""
    m, k = Z_block.shape
    if m == 0 or k == 0:
        return np.zeros(0, dtype=float)
    d_loo = np.empty(m, dtype=float)
    for i in range(m):
        Z_minus = np.delete(Z_block, i, axis=0)
        sig_i = _matrice_covariance_regularisee(Z_minus, shrinkage=shrinkage)
        sig_i_inv = np.linalg.inv(sig_i)
        zi = Z_block[i]
        d_loo[i] = math.sqrt(max(0.0, float(zi @ sig_i_inv @ zi)))
    return d_loo


def _calibrer_bloc_nul(
    specs_bloc: List[Tuple[str, str, str, int]],
    brut: Dict[str, Optional[float]],
    tirages_bloc: List[Dict[str, Optional[float]]],
    ref_label: str,
    n_null: int,
    shrinkage: float,
    orienter_polarite: bool = True,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Calibre un bloc nul (C7 ou C8) avec masquage aligné, LOO et polarité a priori."""
    min_valid = max(8, int(n_null) // 2)
    details: Dict[str, Any] = {}
    candidates: List[Tuple[str, str, str, int]] = []

    for cls, champ, ref_fam, pol in specs_bloc:
        val_obs = brut.get(cls)
        n_ok_cls = sum(1 for t in tirages_bloc if t.get(cls) is not None)
        if val_obs is None or n_ok_cls < min_valid:
            details[cls] = {
                "champ": champ,
                "reference_nulle": f"{ref_fam}:{ref_label}",
                "polarite_a_priori": int(pol) if orienter_polarite else 1,
                "brut": val_obs,
                "z_brut": None,
                "z_invariant": None,
                "n_nuls_valides": int(n_ok_cls),
                "statut": "NON_EVALUABLE",
            }
        else:
            candidates.append((cls, champ, ref_fam, pol))

    if not candidates:
        return [], np.zeros(0), np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), details

    valid_indices = [
        i for i, t in enumerate(tirages_bloc)
        if all(t.get(cls) is not None for cls, _, _, _ in candidates)
    ]

    while len(valid_indices) < min_valid and len(candidates) > 1:
        pire = min(
            candidates,
            key=lambda item: sum(1 for t in tirages_bloc if t.get(item[0]) is not None),
        )
        candidates.remove(pire)
        cls_p, champ_p, ref_p, pol_p = pire
        details[cls_p] = {
            "champ": champ_p,
            "reference_nulle": f"{ref_p}:{ref_label}",
            "polarite_a_priori": int(pol_p) if orienter_polarite else 1,
            "brut": brut.get(cls_p),
            "z_brut": None,
            "z_invariant": None,
            "n_nuls_valides": sum(1 for t in tirages_bloc if t.get(cls_p) is not None),
            "statut": "NON_EVALUABLE_ALIGNEMENT",
        }
        valid_indices = [
            i for i, t in enumerate(tirages_bloc)
            if all(t.get(cls) is not None for cls, _, _, _ in candidates)
        ]

    if len(valid_indices) < min_valid:
        for cls, champ, ref_fam, pol in candidates:
            details[cls] = {
                "champ": champ,
                "reference_nulle": f"{ref_fam}:{ref_label}",
                "polarite_a_priori": int(pol) if orienter_polarite else 1,
                "brut": brut.get(cls),
                "z_brut": None,
                "z_invariant": None,
                "n_nuls_valides": int(len(valid_indices)),
                "statut": "NON_EVALUABLE",
            }
        return [], np.zeros(0), np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), details

    classes_actives: List[str] = []
    z_obs_list: List[float] = []
    z_cols: List[np.ndarray] = []

    for cls, champ, ref_fam, pol in candidates:
        signe = float(pol) if orienter_polarite else 1.0
        val_obs = float(brut[cls])  # type: ignore[arg-type]
        vals_null = np.array(
            [float(tirages_bloc[i][cls]) for i in valid_indices],  # type: ignore[arg-type]
            dtype=float,
        )
        z_brut = _score_normal_rang(val_obs, vals_null)
        z_val = signe * z_brut
        z_col = signe * _scores_normaux_rang_loo(vals_null)
        classes_actives.append(cls)
        z_obs_list.append(z_val)
        z_cols.append(z_col)
        details[cls] = {
            "champ": champ,
            "reference_nulle": f"{ref_fam}:{ref_label}",
            "polarite_a_priori": int(signe),
            "brut": val_obs,
            "z_brut": z_brut,
            "z_invariant": z_val,
            "n_nuls_alignes": int(len(valid_indices)),
            "statut": "CALIBRE",
        }

    z_obs = np.asarray(z_obs_list, dtype=float)
    Z_null = np.column_stack(z_cols)
    sigma_bloc = _matrice_covariance_regularisee(Z_null, shrinkage=shrinkage)
    d_loo_null = _distances_mahalanobis_loo(Z_null, shrinkage=shrinkage)
    return classes_actives, z_obs, Z_null, sigma_bloc, d_loo_null, details


def _assembler_geometrie(
    specs_all: Tuple[Tuple[str, str, str, int], ...],
    brut: Dict[str, Optional[float]],
    tirages_c7: List[Dict[str, Optional[float]]],
    tirages_c8: List[Dict[str, Optional[float]]],
    n_null: int,
    null_c7: str,
    shrinkage: float,
    seed: int,
    orienter_polarite: bool,
    inclure_volatilite_c8: bool,
) -> Dict[str, Any]:
    """Assemble la métrique invariante à partir des tirages C7 et C8 pré-extraits."""
    specs_c7 = [s for s in specs_all if s[2] == "C7"]
    specs_c8 = [s for s in specs_all if s[2] == "C8"]

    cls_c7, z_c7, _, sig_c7, d_loo_c7, det_c7 = _calibrer_bloc_nul(
        specs_c7, brut, tirages_c7, null_c7, int(n_null), shrinkage, orienter_polarite
    )
    cls_c8, z_c8, _, sig_c8, d_loo_c8, det_c8 = _calibrer_bloc_nul(
        specs_c8, brut, tirages_c8, "iaaft", int(n_null), shrinkage, orienter_polarite
    )

    detail_classes: Dict[str, Any] = {}
    for cls, _, _, _ in specs_all:
        if cls in det_c7:
            detail_classes[cls] = det_c7[cls]
        elif cls in det_c8:
            detail_classes[cls] = det_c8[cls]

    classes_actives = cls_c7 + cls_c8
    if len(classes_actives) < 2:
        return {
            "statut": "NON_EVALUABLE",
            "raison": "Moins de 2 classes calibrables dans l'espace nul.",
            "detail_classes": detail_classes,
            "verdict_regime": None,
        }

    k_c7, k_c8 = len(cls_c7), len(cls_c8)
    k = k_c7 + k_c8
    z_vec = np.concatenate([z_c7, z_c8])
    sigma = np.zeros((k, k), dtype=float)
    if k_c7 > 0:
        sigma[:k_c7, :k_c7] = sig_c7
    if k_c8 > 0:
        sigma[k_c7:, k_c7:] = sig_c8
    sigma_inv = np.linalg.inv(sigma)

    d_mahal_c7: Optional[float] = None
    p_mahal_c7: Optional[float] = None
    norme_c7: Optional[float] = None
    if k_c7 > 0:
        sig_c7_inv = np.linalg.inv(sig_c7)
        d_mahal_c7 = float(math.sqrt(max(0.0, float(z_c7 @ sig_c7_inv @ z_c7))))
        p_mahal_c7 = float((1 + np.sum(d_loo_c7 >= d_mahal_c7)) / (1 + len(d_loo_c7)))
        norme_c7 = float(np.linalg.norm(z_c7))

    d_mahal_c8: Optional[float] = None
    p_mahal_c8: Optional[float] = None
    norme_c8: Optional[float] = None
    if k_c8 > 0:
        sig_c8_inv = np.linalg.inv(sig_c8)
        d_mahal_c8 = float(math.sqrt(max(0.0, float(z_c8 @ sig_c8_inv @ z_c8))))
        p_mahal_c8 = float((1 + np.sum(d_loo_c8 >= d_mahal_c8)) / (1 + len(d_loo_c8)))
        norme_c8 = float(np.linalg.norm(z_c8))

    d_mahal = float(math.sqrt(max(0.0, float(z_vec @ sigma_inv @ z_vec))))
    if k_c7 > 0 and k_c8 > 0:
        m_pair = min(len(d_loo_c7), len(d_loo_c8))
        d_loo_full = np.sqrt(d_loo_c7[:m_pair] ** 2 + d_loo_c8[:m_pair] ** 2)
    elif k_c7 > 0:
        d_loo_full = d_loo_c7
    else:
        d_loo_full = d_loo_c8
    p_mahal = float((1 + np.sum(d_loo_full >= d_mahal)) / (1 + len(d_loo_full)))

    # Décomposition orthogonale EXACTE dans la métrique de Mahalanobis
    ones = np.ones(k, dtype=float)
    s_inv_1 = sigma_inv @ ones
    denom_1 = float(ones @ s_inv_1)
    alpha_proj = float(ones @ (sigma_inv @ z_vec)) / denom_1 if denom_1 > 1e-12 else 0.0
    z_par = alpha_proj * ones
    z_perp = z_vec - z_par
    decalage_mahal = float(math.sqrt(max(0.0, float(z_par @ sigma_inv @ z_par))))
    cisaillement_mahal = float(math.sqrt(max(0.0, float(z_perp @ sigma_inv @ z_perp))))
    ratio_cisaillement_mahal = (
        float(cisaillement_mahal / d_mahal) if d_mahal > 1e-12 else 0.0
    )

    # Décomposition euclidienne (explicitement distinguée)
    norme_l2 = float(np.linalg.norm(z_vec))
    decalage_eucl = float(abs(np.mean(z_vec)) * math.sqrt(k))
    cisaillement_eucl = float(math.sqrt(max(0.0, norme_l2 ** 2 - decalage_eucl ** 2)))
    ratio_cisaillement_eucl = (
        float(cisaillement_eucl / norme_l2) if norme_l2 > 1e-12 else 0.0
    )

    return {
        "statut": "CALIBRE_ESPACE_NUL_V2_1",
        "configuration": "volatilite_c8_7" if inclure_volatilite_c8 else "canonique_6",
        "parametres": {
            "n_null": int(n_null),
            "null_c7": null_c7,
            "null_c8": "iaaft",
            "shrinkage": float(shrinkage),
            "seed": int(seed),
            "polarite_a_priori_active": bool(orienter_polarite),
            "inclure_volatilite_c8": bool(inclure_volatilite_c8),
            "structure_covariance": "bloc_diagonale_C7_C8",
            "rangs_nuls": "leave_one_out",
            "p_mahalanobis": "leave_one_out",
        },
        "classes_actives": classes_actives,
        "detail_classes": detail_classes,
        "geometrie_invariante": {
            "distance_mahalanobis": d_mahal,
            "p_empirique_mahalanobis_loo": p_mahal,
            "alpha_projection_1_mahalanobis": alpha_proj,
            "decalage_global_mahalanobis": decalage_mahal,
            "cisaillement_mahalanobis": cisaillement_mahal,
            "ratio_cisaillement_mahalanobis": ratio_cisaillement_mahal,
            "distance_mahalanobis_C7_C1aC4": d_mahal_c7,
            "p_empirique_mahalanobis_C7_loo": p_mahal_c7,
            "distance_mahalanobis_C8": d_mahal_c8,
            "p_empirique_mahalanobis_C8_loo": p_mahal_c8,
            "norme_l2_calibree": norme_l2,
            "decalage_global_euclidien": decalage_eucl,
            "cisaillement_euclidien": cisaillement_eucl,
            "ratio_cisaillement_euclidien": ratio_cisaillement_eucl,
            "norme_sous_espace_C7_C1aC4": norme_c7,
            "norme_sous_espace_C8": norme_c8,
            "conditionnement_sigma_nul": float(np.linalg.cond(sigma)),
        },
        "verdict_regime": None,
        "note": (
            "Coordonnées sans dimension z_i = s_i * Phi^{-1}(F_nul(x_i)) avec polarité "
            "théorique a priori s_i (C1,C4,C6_vol:+1 ; C2,C3,C5,C6:-1), invariantes par "
            "transformation monotone croissante ; covariance bloc-diagonale "
            "diag(Sigma_C7, Sigma_C8), rangs et p-valeurs de Mahalanobis leave-one-out ; "
            "descriptif seulement, jamais verdict de régime."
        ),
    }


def vecteur_tension_invariant(
    mod,
    x: np.ndarray,
    n_null: int = 99,
    null_c7: str = "blanc",
    shrinkage: float = 0.20,
    seed: int = 0,
    orienter_polarite: bool = True,
    inclure_volatilite_c8: bool = False,
) -> Dict[str, Any]:
    """Calcule le Vecteur de Tension calibré dans l'espace nul C7/C8 (v2.1)."""
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 40 or not np.isfinite(x).all():
        raise ValueError("Série 1D finie >= 40 points requise.")
    if n_null < 10:
        raise ValueError("n_null >= 10 requis pour calibrer l'espace nul.")

    specs = (
        REPRESENTANTS_C1_C6 + (REPRESENTANT_VOLATILITE_C8,)
        if inclure_volatilite_c8
        else REPRESENTANTS_C1_C6
    )

    brut = extraire_vecteur_brut(
        mod, x, bloc="all", inclure_volatilite_c8=inclure_volatilite_c8
    )
    rng_c7 = np.random.default_rng(int(seed) + 101)
    rng_c8 = np.random.default_rng(int(seed) + 202)

    tirages_c7 = [
        extraire_vecteur_brut(mod, mod.serie_nulle(x, null_c7, rng_c7), bloc="C7")
        for _ in range(int(n_null))
    ]
    tirages_c8 = [
        extraire_vecteur_brut(
            mod,
            mod.serie_nulle(x, "iaaft", rng_c8),
            bloc="C8",
            inclure_volatilite_c8=inclure_volatilite_c8,
        )
        for _ in range(int(n_null))
    ]

    return _assembler_geometrie(
        specs,
        brut,
        tirages_c7,
        tirages_c8,
        n_null=n_null,
        null_c7=null_c7,
        shrinkage=shrinkage,
        seed=seed,
        orienter_polarite=orienter_polarite,
        inclure_volatilite_c8=inclure_volatilite_c8,
    )


def vecteur_tension_comparatif(
    mod,
    x: np.ndarray,
    n_null: int = 99,
    null_c7: str = "blanc",
    shrinkage: float = 0.20,
    seed: int = 0,
    orienter_polarite: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Évalue côte à côte canonique_6 et volatilite_c8_7 sur les MÊMES tirages nuls."""
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 40 or not np.isfinite(x).all():
        raise ValueError("Série 1D finie >= 40 points requise.")
    if n_null < 10:
        raise ValueError("n_null >= 10 requis pour calibrer l'espace nul.")

    brut = extraire_vecteur_brut(mod, x, bloc="all", inclure_volatilite_c8=True)
    rng_c7 = np.random.default_rng(int(seed) + 101)
    rng_c8 = np.random.default_rng(int(seed) + 202)

    tirages_c7 = [
        extraire_vecteur_brut(mod, mod.serie_nulle(x, null_c7, rng_c7), bloc="C7")
        for _ in range(int(n_null))
    ]
    tirages_c8 = [
        extraire_vecteur_brut(
            mod, mod.serie_nulle(x, "iaaft", rng_c8), bloc="C8", inclure_volatilite_c8=True
        )
        for _ in range(int(n_null))
    ]

    res_canon = _assembler_geometrie(
        REPRESENTANTS_C1_C6,
        brut,
        tirages_c7,
        tirages_c8,
        n_null=n_null,
        null_c7=null_c7,
        shrinkage=shrinkage,
        seed=seed,
        orienter_polarite=orienter_polarite,
        inclure_volatilite_c8=False,
    )
    res_vol = _assembler_geometrie(
        REPRESENTANTS_C1_C6 + (REPRESENTANT_VOLATILITE_C8,),
        brut,
        tirages_c7,
        tirages_c8,
        n_null=n_null,
        null_c7=null_c7,
        shrinkage=shrinkage,
        seed=seed,
        orienter_polarite=orienter_polarite,
        inclure_volatilite_c8=True,
    )
    return {"canonique_6": res_canon, "volatilite_c8_7": res_vol}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Métrique invariante du Vecteur de Tension (espace nul C7/C8, v2.1)"
    )
    ap.add_argument("--monolithe", default="Monolithe_2.17.0_Theoreme_TLog.py")
    ap.add_argument("--input", required=True, help="CSV contenant la série")
    ap.add_argument("--column", help="Colonne à analyser")
    ap.add_argument("--n-null", type=int, default=99)
    ap.add_argument(
        "--null-c7",
        default="blanc",
        choices=("blanc", "fbm_h05", "blocs", "residus"),
    )
    ap.add_argument("--shrinkage", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--avec-volatilite-c8",
        action="store_true",
        help="Ajoute le représentant C6_vol = lag1(|x - x_bar|) dans le sous-espace C8",
    )
    ap.add_argument(
        "--sans-polarite",
        action="store_true",
        help="Désactive l'orientation théorique a priori des signes",
    )
    ap.add_argument("--output")
    q = ap.parse_args()

    mod = charger_monolithe(q.monolithe)
    header, mat = mod.charger_tableau(q.input)
    col = q.column or (
        header[1] if len(header) > 1 and header[0] in ("t", "step", "index") else header[0]
    )
    x = mat[:, header.index(col)]
    res = vecteur_tension_invariant(
        mod,
        x,
        n_null=q.n_null,
        null_c7=q.null_c7,
        shrinkage=q.shrinkage,
        seed=q.seed,
        orienter_polarite=not q.sans_polarite,
        inclure_volatilite_c8=bool(q.avec_volatilite_c8),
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