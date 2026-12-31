#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mise à jour automatique de Monolithe_2.16.1_Theoreme_TLog.py vers 2.16.2.

Ajoute dans le Volet 3 (--mode flot) :
  1. Intervalles de confiance bootstrap (IC95) sur (R_A, s_A, a_A) appris sur A.
  2. Test de falsification par permutation des étiquettes D sur le bloc B
     (p-valeur hors échantillon prouvant que la réduction d'erreur provient
     bien de la dépendance en (D - R) ln b).
  3. Mise à jour des contrats CLI (--n-boot, --n-perm), des autotests et
     recalcul automatique du sceau SCEAU_SHA256.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys


NOUVELLES_FONCTIONS_FLOT = '''
def _bootstrap_flot_bernoulli_A(D_a, b_a, u_a, n_boot=40, seed=0):
    """IC95 bootstrap par grappes de dimensions D sur (R_A, s_A, a_A)."""
    D_a = np.asarray(D_a, dtype=float)
    b_a = np.asarray(b_a, dtype=float)
    u_a = np.asarray(u_a, dtype=float)
    d_uniq = sorted(set(D_a.tolist()))
    n_boot = int(n_boot)
    if n_boot <= 0:
        return {
            "statut": "NON_DEMANDE",
            "n_boot": 0, "n_valides": 0,
            "ic95_R_A": None, "ic95_s_A": None, "ic95_a_A": None,
            "largeur_ic95_R_A": None,
        }
    rng = np.random.default_rng(int(seed) + 20261231)
    r_vals, s_vals, a_vals = [], [], []
    for _ in range(n_boot):
        if len(d_uniq) >= 4:
            # Rééchantillonnage par grappes de dimensions D (avec remise)
            d_sample = rng.choice(d_uniq, size=len(d_uniq), replace=True)
            if len(set(d_sample.tolist())) < 3:
                continue
            idx = np.concatenate([np.where(D_a == d)[0] for d in d_sample])
        else:
            # Repli stratifié par points si exactement 3 dimensions
            idx = rng.integers(0, len(D_a), size=len(D_a))
            if len(set(D_a[idx].tolist())) < 3:
                continue
        try:
            cal_b = _calibrer_flot_bernoulli_A(D_a[idx], b_a[idx], u_a[idx])
            if (math.isfinite(cal_b["R_appris_A"])
                    and math.isfinite(cal_b["s_appris_A"])
                    and math.isfinite(cal_b["a_appris_A"])):
                r_vals.append(cal_b["R_appris_A"])
                s_vals.append(cal_b["s_appris_A"])
                a_vals.append(cal_b["a_appris_A"])
        except Exception:
            continue
    if len(r_vals) < 10:
        return {
            "statut": "INSUFFISANT",
            "n_boot": n_boot, "n_valides": len(r_vals),
            "ic95_R_A": None, "ic95_s_A": None, "ic95_a_A": None,
            "largeur_ic95_R_A": None,
        }
    r_lo, r_hi = np.percentile(r_vals, [2.5, 97.5])
    s_lo, s_hi = np.percentile(s_vals, [2.5, 97.5])
    a_lo, a_hi = np.percentile(a_vals, [2.5, 97.5])
    return {
        "statut": "CALCULE",
        "n_boot": n_boot,
        "n_valides": len(r_vals),
        "ic95_R_A": [float(r_lo), float(r_hi)],
        "ic95_s_A": [float(s_lo), float(s_hi)],
        "ic95_a_A": [float(a_lo), float(a_hi)],
        "largeur_ic95_R_A": float(r_hi - r_lo),
    }


def _permutation_D_bloc_B(D_b, b_b, u_b, R_a, s_a, a_a, mae_obs,
                          n_perm=99, seed=0):
    """Test de falsification par permutation des étiquettes D sur le bloc B.

    Permute les valeurs de D entre les trajectoires du bloc B (à grilles b
    et ancres u0 inchangées) et mesure la fréquence où une assignation
    aléatoire de D obtient une MAE <= mae_obs.
    """
    D_b = np.asarray(D_b, dtype=float)
    b_b = np.asarray(b_b, dtype=float)
    u_b = np.asarray(u_b, dtype=float)
    n_perm = int(n_perm)
    d_uniq = sorted(set(D_b.tolist()))
    if n_perm <= 0 or len(d_uniq) < 2:
        return {
            "statut": "NON_CALCULE",
            "n_perm": n_perm,
            "p_valeur_permutation_D": None,
            "mae_observee": float(mae_obs),
            "mae_permutation_mediane": None,
        }
    trajs = []
    for d_val in d_uniq:
        sel = D_b == d_val
        ord_i = np.argsort(b_b[sel])
        bs_t = b_b[sel][ord_i]
        us_t = u_b[sel][ord_i]
        if len(bs_t) >= 2:
            trajs.append((d_val, bs_t, us_t))
    if len(trajs) < 2:
        return {
            "statut": "INSUFFISANT",
            "n_perm": n_perm,
            "p_valeur_permutation_D": None,
            "mae_observee": float(mae_obs),
            "mae_permutation_mediane": None,
        }
    rng = np.random.default_rng(int(seed) + 9973)
    d_labels = np.array([t[0] for t in trajs], dtype=float)
    maes_perm = []
    nb_le = 0
    for _ in range(n_perm):
        d_perm = rng.permutation(d_labels)
        yt_p, yp_p = [], []
        for d_p, (_, bs_t, us_t) in zip(d_perm, trajs):
            u0_t, b0_t = float(us_t[0]), float(bs_t[0])
            preds = flot_bernoulli_exact(
                bs_t[1:], float(d_p), R=R_a, s=s_a, a=a_a,
                u0=u0_t, b0=b0_t)
            yt_p.extend(np.log(us_t[1:]).tolist())
            yp_p.extend(np.log(np.maximum(preds, 1e-300)).tolist())
        mae_p = float(np.mean(np.abs(
            np.asarray(yt_p) - np.asarray(yp_p))))
        maes_perm.append(mae_p)
        if mae_p <= float(mae_obs) + 1e-12:
            nb_le += 1
    p_val = float((1 + nb_le) / (1 + n_perm))
    return {
        "statut": "CALCULE",
        "n_perm": n_perm,
        "p_valeur_permutation_D": p_val,
        "mae_observee": float(mae_obs),
        "mae_permutation_mediane": float(np.median(maes_perm)),
        "rejet_hasard_D_alpha_0_05": bool(p_val < 0.05),
    }
'''


def resceller(contenu: str) -> str:
    """Recalcule et injecte SCEAU_SHA256 sur le texte du monolithe."""
    b = contenu.encode("utf-8")
    m = re.search(rb"(?m)^SCEAU_SHA256 = '([0-9a-f]{64})'$", b)
    if not m:
        raise RuntimeError("SCEAU_SHA256 introuvable dans le fichier.")
    a, c = m.span(1)
    sceau = hashlib.sha256(b[:a] + b"0" * 64 + b[c:]).hexdigest().encode("ascii")
    return (b[:a] + sceau + b[c:]).decode("utf-8")


def appliquer_patch(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    txt = src_path.read_text(encoding="utf-8")

    # 1. Version 2.16.2
    txt = txt.replace(
        'VERSION = "2.16.1-universel-propre-theoreme-tlog"',
        'VERSION = "2.16.2-universel-propre-theoreme-tlog"',
        1,
    )

    # 2. Ajouter --n-boot et --n-perm dans CONTRATS_ROUTES["--theoreme-tlog"]
    cible_contrat = "'--n-null': ('int', 0), '--seed': ('int', 0), '--output': ('str', None)"
    remp_contrat = (
        "'--n-null': ('int', 0), '--n-boot': ('int', 30), "
        "'--n-perm': ('int', 99), '--seed': ('int', 0), '--output': ('str', None)"
    )
    if cible_contrat not in txt:
        raise RuntimeError("Bloc CONTRATS_ROUTES['--theoreme-tlog'] introuvable.")
    txt = txt.replace(cible_contrat, remp_contrat, 1)

    # 3. Insérer les fonctions bootstrap et permutation juste avant theoreme_flot_local
    ancre_fn = "def theoreme_flot_local(R=4.0, s=1.0, a=0.5, u0=0.2,"
    if ancre_fn not in txt:
        raise RuntimeError("Fonction theoreme_flot_local introuvable.")
    txt = txt.replace(ancre_fn, NOUVELLES_FONCTIONS_FLOT + "\n\n" + ancre_fn, 1)

    # 4. Étendre la signature de theoreme_flot_local
    txt = txt.replace(
        "                        header=None, mat=None, protocol=None,\n"
        "                        protocol_sha256=None):",
        "                        header=None, mat=None, protocol=None,\n"
        "                        protocol_sha256=None, n_boot=30,\n"
        "                        n_perm=99, seed=0):",
        1,
    )

    # 5. Brancher bootstrap et permutation dans validation_empirique
    cible_val = (
        '                        validation_empirique = {\n'
        '                            "statut": st,\n'
        '                            "protocole_sha256": protocol_sha256,\n'
        '                            "calibration_A": cal,\n'
        '                            "evaluation_B_hors_echantillon": {\n'
        '                                "n_points_evalues_hors_ancres": len(y_true),\n'
        '                                "mae_ln_u_modele": mae_mod,\n'
        '                                "mae_ln_u_baseline_constante": mae_cst,\n'
        '                                "reduction_mae_vs_constante": red_mae,\n'
        '                                "r2_ln_u_test": r2_b,\n'
        '                                "concordance_signe_direction": conc,\n'
        '                            },\n'
        '                            "seuils_geles": sg,\n'
        '                        }'
    )
    remp_val = (
        '                        boot_a = _bootstrap_flot_bernoulli_A(\n'
        '                            D_all[m_a], b_all[m_a], u_all[m_a],\n'
        '                            n_boot=int(n_boot), seed=int(seed))\n'
        '                        perm_b = _permutation_D_bloc_B(\n'
        '                            D_b, b_b, u_b, R_a, s_a, a_a, mae_mod,\n'
        '                            n_perm=int(n_perm), seed=int(seed))\n'
        '                        validation_empirique = {\n'
        '                            "statut": st,\n'
        '                            "protocole_sha256": protocol_sha256,\n'
        '                            "calibration_A": cal,\n'
        '                            "bootstrap_ic95_A": boot_a,\n'
        '                            "evaluation_B_hors_echantillon": {\n'
        '                                "n_points_evalues_hors_ancres": len(y_true),\n'
        '                                "mae_ln_u_modele": mae_mod,\n'
        '                                "mae_ln_u_baseline_constante": mae_cst,\n'
        '                                "reduction_mae_vs_constante": red_mae,\n'
        '                                "r2_ln_u_test": r2_b,\n'
        '                                "concordance_signe_direction": conc,\n'
        '                            },\n'
        '                            "falsification_permutation_D_B": perm_b,\n'
        '                            "seuils_geles": sg,\n'
        '                        }'
    )
    if cible_val not in txt:
        raise RuntimeError("Bloc validation_empirique introuvable.")
    txt = txt.replace(cible_val, remp_val, 1)

    # 6. Propager n_boot, n_perm, seed dans theoreme_tlog et route_theoreme_tlog
    txt = txt.replace(
        "                  n_null=0, seed=0, explicite=False):",
        "                  n_null=0, n_boot=30, n_perm=99, seed=0, explicite=False):",
        1,
    )
    txt = txt.replace(
        "            protocol=protocol, protocol_sha256=protocol_sha256)",
        "            protocol=protocol, protocol_sha256=protocol_sha256,\n"
        "            n_boot=int(n_boot), n_perm=int(n_perm), seed=int(seed))",
        1,
    )
    txt = txt.replace(
        '    ap.add_argument("--n-null", type=int, default=0)\n',
        '    ap.add_argument("--n-null", type=int, default=0)\n'
        '    ap.add_argument("--n-boot", type=int, default=30)\n'
        '    ap.add_argument("--n-perm", type=int, default=99)\n',
        1,
    )
    txt = txt.replace(
        "            n_null=q.n_null, seed=q.seed,\n",
        "            n_null=q.n_null, n_boot=q.n_boot, n_perm=q.n_perm, seed=q.seed,\n",
        1,
    )

    # 7. Enrichir theoreme_tlog_autotest (IC95 bootstrap + p-valeur permutation D)
    txt = txt.replace(
        '    v3_emp = theoreme_flot_local(header=["D", "b", "u", "bloc"], mat=mat)\n',
        '    v3_emp = theoreme_flot_local(\n'
        '        header=["D", "b", "u", "bloc"], mat=mat,\n'
        '        n_boot=20, n_perm=49, seed=7)\n',
        1,
    )
    txt = txt.replace(
        '        "v3_hors_echantillon_confirme": (\n'
        '            val_emp is not None\n'
        '            and val_emp["statut"] == "THEOREME_LOCAL_CONFIRME_HORS_ECHANTILLON"\n'
        '            and abs(val_emp["calibration_A"]["R_appris_A"] - 4.0) < 0.15),\n',
        '        "v3_hors_echantillon_confirme": (\n'
        '            val_emp is not None\n'
        '            and val_emp["statut"] == "THEOREME_LOCAL_CONFIRME_HORS_ECHANTILLON"\n'
        '            and abs(val_emp["calibration_A"]["R_appris_A"] - 4.0) < 0.15),\n'
        '        "v3_bootstrap_ic95_calcule": (\n'
        '            val_emp is not None\n'
        '            and val_emp["bootstrap_ic95_A"]["statut"] == "CALCULE"\n'
        '            and val_emp["bootstrap_ic95_A"]["ic95_R_A"] is not None),\n'
        '        "v3_permutation_D_significative": (\n'
        '            val_emp is not None\n'
        '            and val_emp["falsification_permutation_D_B"]["statut"] == "CALCULE"\n'
        '            and val_emp["falsification_permutation_D_B"]["p_valeur_permutation_D"] < 0.05),\n',
        1,
    )

    # 8. Re-sceller SCEAU_SHA256
    txt = resceller(txt)
    dst_path.write_text(txt, encoding="utf-8")
    sha_fichier = hashlib.sha256(dst_path.read_bytes()).hexdigest()
    print(f"OK : {dst_path} généré et scellé (SHA-256 fichier : {sha_fichier[:16]}...)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Met à jour le monolithe 2.16.1 vers 2.16.2")
    ap.add_argument("--src", default="Monolithe_2.16.1_Theoreme_TLog.py")
    ap.add_argument("--dst", default="Monolithe_2.16.2_Theoreme_TLog.py")
    q = ap.parse_args()
    appliquer_patch(pathlib.Path(q.src), pathlib.Path(q.dst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())