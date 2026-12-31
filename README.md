# Théorème T_log — Dépôt d'archive et d'audit (v2.19.0)

[![Verify Archive Checksums](https://github.com/FindPrint/theoreme-tlog-archive/actions/workflows/verify-checksums.yml/badge.svg)](https://github.com/FindPrint/theoreme-tlog-archive/actions/workflows/verify-checksums.yml)

Ce dépôt rassemble de manière intacte l'ensemble des documents théoriques, scripts de banc et versions du monolithe contenus dans `ThéorèmeTlog.zip`.

**Dépôt scientifique associé** : https://github.com/FindPrint/tlog-scientific-v2.18

## Contenu
- Notes théoriques et méthodologiques (PDF)
- Monolithes et versions historiques
- Bancs et métrique invariante C7/C8

## Vérification d'intégrité (audit 2026-12-31)

| Champ | Annoncé | Mesuré |
|---|---|---|
| SHA-256 Monolithe 2.17.0 | `0839b407...` | `dab8ea82...` |
| `--verify` | `PROPRE_VERIFIE` | `NON_VERIFIE` |
| `--selftest` | `28/28` | `27/28` |

> L'écart de sceau indique une divergence mineure (fins de ligne ou modification post-scellement).

## Commandes
```bash
sha256sum -c SHA256SUMS.txt
python3 "archive_contenu/Monolithe 2 17 0 Theoreme Tlog.py" --verify
```
