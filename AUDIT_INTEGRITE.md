# Audit d'intégrité et de traçabilité — `ThéorèmeTlog.zip` (v2.20.0)

**Date de l'audit** : 31 décembre 2026  
**Source de référence** : `ThéorèmeTlog.zip` (19 fichiers originaux, 1 860 482 octets compressés)  
**Statut de l'archive dans ce dépôt** : **19/19 fichiers présents et vérifiés octet-pour-octet** (`archive_contenu/**` configuré en mode binaire `-text` dans `.gitattributes` afin d'empêcher toute conversion CRLF/LF par Git).

---

## 1. Corrections majeures par rapport à l'état antérieur sur GitHub (v2.19.0)

Lors de l'audit du 31 décembre 2026, trois défauts critiques ont été identifiés et corrigés :

1. **Archive vide sur GitHub** : Le dépôt distant ne contenait aucun fichier dans `archive_contenu/` et un fichier `SHA256SUMS.txt` factice (*placeholder* textuel). **Corrigé** : l'ensemble des 19 fichiers originaux est désormais versionné intact.
2. **Omission de `TLog.txt` (18 050 octets)** : Le fichier `TLog.txt` (taxonomie initiale des classes d'estimateurs de dimension) figurait dans `ThéorèmeTlog.zip` mais avait été omis des packages v2.18/v2.19. **Corrigé** : restauré octet-pour-octet (`SHA-256 : a9cf6880aa0a5169...`).
3. **CI tolérante aux échecs** : Le workflow `.github/workflows/verify-checksums.yml` masquait l'échec via `|| echo ...`, produisant un badge vert trompeur. **Corrigé** : le workflow CI échoue désormais immédiatement au moindre octet altéré ou fichier manquant.

---

## 2. Résolution forensique de l'écart de sceau sur `Monolithe 2 17 0 Theoreme Tlog.py`

La note méthodologique PDF 2.17.0 annonçait un sceau vérifié (`PROPRE_VERIFIE`, `28/28`). L'audit direct du fichier archivé dans `ThéorèmeTlog.zip` établit les faits mesurés suivants :

| Indicateur audité | Valeur annoncée (Note PDF 2.17.0) | Valeur mesurée sur le fichier intact |
|---|---|---|
| Taille brute | — | `853 599` octets |
| Fins de ligne (`CRLF` / `LF`) | — | **`0` CRLF**, `18 739` LF (UNIX pur) |
| SHA-256 brut du fichier | `0839b407c057749a4104ea05eb57a664aecb2683dfc12e68d44eef9639217a1e` | `dab8ea820beacd763d5d1efbf6a36b56b46466c311dc6764c131cb169f614667` |
| `SCEAU_SHA256` embarqué (ligne interne) | — | `fac41d0dcbb0271030c357b7f8d936c89a3267a38f843414fe20dda467e3781c` |
| SHA-256 canonique calculé (`SCEAU_SHA256` mis à `0*64`) | `fac41d0d...` (attendu pour `verified: true`) | `ac4bba93332f8d4af51129bbf5611d886ace3549918e807026dddae846a542a3` |
| `--verify` | `PROPRE_VERIFIE` (`seal_verified: true`) | **`NON_VERIFIE`** (`seal_verified: false`) |
| `--selftest` | `28/28` | **`27/28`** (seul `verify_propre: false` échoue ; les 27 autres contrats logiciels passent) |

**Conclusion forensique** :
- L'hypothèse antérieure d'une simple conversion de fins de ligne Windows (`CRLF`) est **réfutée** (`0` CRLF présent dans le fichier).
- Le fichier a subi une modification mineure postérieure au scellement initial, sans altérer aucun des 27 contrats fonctionnels de `--selftest`.
- Conformément aux standards d'archivage scientifique, **le fichier original n'a PAS été re-scellé ni modifié** : son état exact issu de `ThéorèmeTlog.zip` est préservé et documenté de manière transparente.

---

## 3. Inventaire complet des 19 fichiers archivés

| # | Fichier (`archive_contenu/`) | Octets | Rôle | SHA-256 (16 premiers car.) |
|---:|---|---:|---|---|
| 1 | `Note formelle — Les trois théorèmes T_log.pdf` | 173 938 | Formalisation mathématique (3 théorèmes + protocole A/B) | `48bfcee1d53f4d3c` |
| 2 | `Note méthodologique — Garde de support, métrique invariante C7_C8 et falsification T_log (2.17.0).pdf` | 235 775 | Note méthodologique révisée v2.17.0 (banc 100 rép.) | `e565790c851c240d` |
| 3 | `Note méthodologique — Garde de support, métrique invariante C7_C8 et falsification T_log.pdf` | 139 298 | Note méthodologique antérieure | `b5d8324aa4ec962e` |
| 4 | `TLog.txt` | 18 050 | Taxonomie initiale des classes 1–4 (restauré en v2.20.0) | `a9cf6880aa0a5169` |
| 5 | `Théorie C1-C8.txt` | 22 123 | Taxonomie complète des classes d'ancres C1–C8 | `60717262c14c64d2` |
| 6 | `Monolithe 2 17 0 Theoreme Tlog.py` | 853 599 | Monolithe v2.17.0 (27/28 selftest, sceau audité ci-dessus) | `dab8ea820beacd76` |
| 7 | `Monolithe_2.16.1_Theoreme_TLog.py` | 843 911 | Monolithe v2.16.1 | `42bcf32d3d7df8e9` |
| 8 | `Monolithe_2.16.0_Theoreme_TLog.py` | 842 681 | Monolithe v2.16.0 | `e229967dd501a665` |
| 9 | `Monolithe 2.15.0.py.txt` | 797 131 | Monolithe v2.15.0 | `4057bcb4c8b70655` |
| 10 | `TLog_V3_2_6_Universel_Candidate.py.txt` | 792 605 | Candidat historique V3.2.6 | `0165f55e785885c9` |
| 11 | `Tlog Universel Agnostique V4 (6).py` | 1 082 022 | Branche historique V4 agnostique | `842d16060feba1d5` |
| 12 | `Metrique Vecteur Tension.py` | 20 102 | Métrique invariante Vecteur de Tension (v2.0) | `ca1da02e69dc3016` |
| 13 | `Metrique Vecteur Tension (2).py` | 22 991 | Métrique invariante Vecteur de Tension (v2.1) | `5fd0fff37d058822` |
| 14 | `Métrique invariante du Vecteur de Tension (espace nul C7_C8).py` | 11 427 | Module compact métrique espace nul C7/C8 | `b9abd1187c2f1457` |
| 15 | `Banc Separation C7 C8.py` | 15 935 | Banc comparatif C7 vs C8 (v1) | `9e5976a9901a7a7c` |
| 16 | `Banc Separation C7 C8 (2).py` | 20 708 | Banc comparatif C7 vs C8 (v2.1, 100 rép.) | `1c8b7472b45ad1dd` |
| 17 | `Banc de falsification pour la séparation C7 vs C8.py` | 7 679 | Banc de falsification initial C7 vs C8 | `7d64a4e1240454d1` |
| 18 | `Mise à jour 2.16.2 (IC95 bootstrap et permutation de D).py` | 13 561 | Patch bootstrap IC95 et permutation de $D$ (v2.16.2) | `efcfc2d4a36d935a` |
| 19 | `resultats_banc_c7_c8_100rep_comparatif.json` | 21 874 | Résultats JSON du banc apparié à 100 réplications | `7c7045068d7f9102` |
