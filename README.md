# Théorème T_log — Dépôt d'archive et d'audit (2026-12-31)

Ce dépôt rassemble de manière intacte l'ensemble des documents théoriques, scripts de banc et versions du monolithe contenus dans `ThéorèmeTlog.zip` (SHA-256 de l'archive originale : `72ad04558c4567345fc81b371810f1f7bb12281262aca1e749f98618f3485669`).

## Contenu du dossier `archive_contenu/`
- **Notes théoriques et méthodologiques (PDF)** :
  - `Note formelle — Les trois théorèmes T_log.pdf` (Théorème 1 : unicité logarithmique ; Théorème 2 : non-injectivité de la moyenne ; Théorème 3 : bifurcation transcritique locale du flot).
  - `Note méthodologique — Garde de support, métrique invariante C7_C8 et falsification T_log (2.17.0).pdf`.
- **Monolithes et versions historiques** :
  - `Monolithe 2 17 0 Theoreme Tlog.py` (copie principale auditée)
  - `Monolithe_2.16.0_Theoreme_TLog.py`, `Monolithe_2.16.1_Theoreme_TLog.py`, `Monolithe 2.15.0.py.txt`, `TLog_V3_2_6_Universel_Candidate.py.txt`, `Tlog Universel Agnostique V4 (6).py`
- **Bancs et métrique invariante C7/C8** :
  - `Metrique Vecteur Tension (2).py`, `Banc Separation C7 C8 (2).py`, `resultats_banc_c7_c8_100rep_comparatif.json`

## Vérification d'intégrité du Monolithe 2.17.0 (audit du 2026-12-31)

| Champ | Annoncé dans la Note PDF 2.17.0 | Mesuré réellement sur le fichier extrait |
|---|---|---|
| SHA-256 | `0839b407c057749a4104ea05eb57a664aecb2683dfc12e68d44eef9639217a1e` | `dab8ea820beacd763d5d1efbf6a36b56b46466c311dc6764c131cb169f614667` |
| `--verify` | `PROPRE_VERIFIE` | `NON_VERIFIE` (`seal_verified: false`) |
| `--selftest` | `28/28` | `27/28` (`verify_propre: false`) |

> Cet écart de sceau indique uniquement que l'empreinte interne attendue ne correspond plus exactement aux octets actuels du fichier livré (par ex. modification mineure ou fins de ligne après scellement).

## Commandes de vérification locale

```bash
python3 "archive_contenu/Monolithe 2 17 0 Theoreme Tlog.py" --verify
python3 "archive_contenu/Monolithe 2 17 0 Theoreme Tlog.py" --selftest
sha256sum -c SHA256SUMS.txt
```

## Publication

Dépôt créé et maintenu sur https://github.com/FindPrint/theoreme-tlog-archive
