#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Banc de falsification dédié à la séparation empirique C7 vs C8.

Teste l'hypothèse de travail de la théorie C1-C8 :
  - Sur des processus LINÉAIRES autocorrélés (AR(1), fBm, bruit rose),
    C7 (bruit blanc) doit rejeter le nul sur C1-C4 (présence de structure
    linéaire), tandis que C8 (IAAFT, qui préserve spectre et marginales)
    doit rester dans le nul sur C5-C6 (taux de faux positifs contrôlé).
  - Sur des dynamiques NON LINÉAIRES (carte logistique chaotique, carte de
    Hénon, modulation non linéaire de phase), C8 (IAAFT) doit décrocher
    au-delà du spectre linéaire sur C5-C6.

Produit un tableau de synthèse et un JSON reproductible sans aucune
revendication d'universalité hors des familles testées.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List

import numpy as np

from metrique_vecteur_tension import (
    charger_monolithe,
    vecteur_tension_invariant,
)


def _gen_ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0.0, 1.0, n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + eps[i]
    return x[200:]


def _gen_fbm_h05(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.cumsum(rng.normal(0.0, 1.0, n))


def _gen_bruit_rose(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(0.0, 1.0, n)
    f = np.fft.rfftfreq(n)
    spec = np.fft.rfft(w)
    filtre = np.where(f > 0, 1.0 / np.sqrt(np.maximum(f, 1e-12)), 0.0)
    return np.fft.irfft(spec * filtre, n=n)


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


FAMILLES = {
    "lin_AR1_phi085": ("lineaire", lambda n, r: _gen_ar1(n, 0.85, r)),
    "lin_fBm_H05": ("lineaire", _gen_fbm_h05),
    "lin_bruit_rose": ("lineaire", _gen_bruit_rose),
    "nonlin_logistique_r4": ("non_lineaire", _gen_logistique),
    "nonlin_henon": ("non_lineaire", _gen_henon),
    "nonlin_phase_cubique": ("non_lineaire", _gen_chirp_nonlineaire),
}


def executer_banc(
    monolithe_path: str,
    n_points: int = 300,
    n_replicates: int = 5,
    n_null: int = 30,
    seuil_z: float = 1.96,
    seed: int = 20261231,
) -> Dict:
    mod = charger_monolithe(monolithe_path)
    rng = np.random.default_rng(int(seed))
    resultats: Dict[str, Dict] = {}

    for nom, (nature, gen_fn) in FAMILLES.items():
        decrochages_c7 = 0
        decrochages_c8 = 0
        normes_c7: List[float] = []
        normes_c8: List[float] = []
        cisaillements: List[float] = []

        for rep in range(int(n_replicates)):
            x = gen_fn(int(n_points), rng)
            out = vecteur_tension_invariant(
                mod, x, n_null=int(n_null), null_c7="blanc",
                seed=int(seed) + rep * 97,
            )
            det = out.get("detail_classes") or {}
            geo = out.get("geometrie_invariante") or {}

            z_c7 = [abs(det[c]["z_invariant"]) for c in ("C1", "C2", "C3", "C4")
                    if det.get(c, {}).get("z_invariant") is not None]
            z_c8 = [abs(det[c]["z_invariant"]) for c in ("C5", "C6")
                    if det.get(c, {}).get("z_invariant") is not None]

            if z_c7 and max(z_c7) >= float(seuil_z):
                decrochages_c7 += 1
            if z_c8 and max(z_c8) >= float(seuil_z):
                decrochages_c8 += 1
            if geo.get("norme_sous_espace_C7_C1aC4") is not None:
                normes_c7.append(float(geo["norme_sous_espace_C7_C1aC4"]))
            if geo.get("norme_sous_espace_C8_C5aC6") is not None:
                normes_c8.append(float(geo["norme_sous_espace_C8_C5aC6"]))
            if geo.get("ratio_cisaillement") is not None:
                cisaillements.append(float(geo["ratio_cisaillement"]))

        resultats[nom] = {
            "nature": nature,
            "n_replicates": int(n_replicates),
            "taux_decrochage_C7_sur_C1aC4": decrochages_c7 / float(n_replicates),
            "taux_decrochage_C8_sur_C5aC6": decrochages_c8 / float(n_replicates),
            "norme_C7_mediane": float(np.median(normes_c7)) if normes_c7 else None,
            "norme_C8_mediane": float(np.median(normes_c8)) if normes_c8 else None,
            "ratio_cisaillement_median": float(np.median(cisaillements)) if cisaillements else None,
        }

    lin_fp_c8 = [v["taux_decrochage_C8_sur_C5aC6"]
                 for v in resultats.values() if v["nature"] == "lineaire"]
    nonlin_tp_c8 = [v["taux_decrochage_C8_sur_C5aC6"]
                    for v in resultats.values() if v["nature"] == "non_lineaire"]
    fp_moy = float(np.mean(lin_fp_c8)) if lin_fp_c8 else None
    tp_moy = float(np.mean(nonlin_tp_c8)) if nonlin_tp_c8 else None

    if fp_moy is not None and tp_moy is not None and fp_moy <= 0.20 and tp_moy >= 0.70:
        statut = "SEPARATION_C7_C8_CONFIRMEE_SUR_BANC"
    elif fp_moy is not None and tp_moy is not None and tp_moy > fp_moy + 0.20:
        statut = "SEPARATION_C7_C8_PARTIELLE"
    else:
        statut = "SEPARATION_C7_C8_NON_DEMONTREE"

    return {
        "statut": statut,
        "parametres": {
            "n_points": int(n_points),
            "n_replicates": int(n_replicates),
            "n_null": int(n_null),
            "seuil_z": float(seuil_z),
            "seed": int(seed),
        },
        "synthese": {
            "taux_faux_positifs_C8_sur_lineaire": fp_moy,
            "taux_detection_C8_sur_non_lineaire": tp_moy,
            "ecart_separation_C8": (
                float(tp_moy - fp_moy)
                if (tp_moy is not None and fp_moy is not None) else None
            ),
        },
        "par_famille": resultats,
        "note": (
            "Audit empirique de la séparation C7 (nulls simples) vs C8 (IAAFT) ; "
            "valide uniquement sur les familles testées, aucune universalité revendiquée."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Banc de falsification C7 vs C8")
    ap.add_argument("--monolithe", default="Monolithe_2.17.0_Theoreme_TLog.py")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-replicates", type=int, default=5)
    ap.add_argument("--n-null", type=int, default=30)
    ap.add_argument("--seuil-z", type=float, default=1.96)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--output")
    q = ap.parse_args()

    out = executer_banc(
        q.monolithe, n_points=q.n_points, n_replicates=q.n_replicates,
        n_null=q.n_null, seuil_z=q.seuil_z, seed=q.seed,
    )
    texte = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if q.output:
        pathlib.Path(q.output).write_text(texte, encoding="utf-8")
    else:
        sys.stdout.write(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())