# Théorème T_log — Archive historique intacte et audit d'intégrité (v2.20.0)

[![Verify Archive Integrity](https://github.com/FindPrint/theoreme-tlog-archive/actions/workflows/verify-checksums.yml/badge.svg)](https://github.com/FindPrint/theoreme-tlog-archive/actions/workflows/verify-checksums.yml)

Dépôt d'archivage **complet et intact (19/19 fichiers)** rassemblant sans aucune modification les notes formelles, notes méthodologiques, taxonomie C1–C8, scripts de bancs C7/C8 et versions historiques du monolithe issus de `ThéorèmeTlog.zip`.

- **Dépôt d'archive théorique (ce dépôt)** : https://github.com/FindPrint/theoreme-tlog-archive
- **Dépôt scientifique et pipeline reproductible associé (v2.20.0)** : https://github.com/FindPrint/tlog-scientific-v2.18
- **Rapport forensique complet** : [AUDIT_INTEGRITE.md](AUDIT_INTEGRITE.md)

> **Discipline épistémique** : Ce dépôt est une archive historique et logicielle vérifiable par empreintes SHA-256. Conformément aux notes formelles archivées, aucune universalité physique de $R = 4$ ni aucun diagnostic clinique ou thérapeutique n'est revendiqué par les scripts archivés seuls.

## Structure du dépôt

```text
theoreme-tlog-archive/
├── .github/workflows/verify-checksums.yml  # CI stricte (zéro tolérance aux échecs)
├── .gitattributes                          # Protection binaire (-text) de archive_contenu/
├── AUDIT_INTEGRITE.md                      # Audit forensique complet (19/19 fichiers + sceau v2.17.0)
├── CITATION.cff                            # Métadonnées de citation internationale
├── README.md                               # Ce fichier
├── SHA256SUMS.txt                          # Empreintes SHA-256 complètes et vérifiées en CI
├── scripts/
│   └── verify_archive.py                   # Vérificateur autonome multi-plateforme (Linux/macOS/Windows)
└── archive_contenu/                        # 19/19 fichiers originaux intacts de ThéorèmeTlog.zip
```

## Vérification reproductible en 1 commande

### Linux / macOS / CI
```bash
sha256sum -c SHA256SUMS.txt
python3 scripts/verify_archive.py
```

### Windows (PowerShell)
```powershell
python scripts/verify_archive.py
```

## Résumé de l'audit du sceau (`Monolithe 2 17 0 Theoreme Tlog.py`)

| Indicateur | Annoncé (Note PDF 2.17.0) | Mesuré sur l'archive intacte |
|---|---|---|
| SHA-256 brut | `0839b407...` | `dab8ea820beacd763d5d1efbf6a36b56b46466c311dc6764c131cb169f614667` |
| Fins de ligne | — | UNIX `LF` pur (`0` `CRLF`) — modification mineure post-scellement confirmée |
| `--verify` | `PROPRE_VERIFIE` | `NON_VERIFIE` (`seal_verified: false`) |
| `--selftest` | `28/28` | `27/28` (seul `verify_propre: false` échoue ; 27/27 contrats fonctionnels OK) |

Pour les détails complets (hashes complets, inventaire des 19 fichiers incluant `TLog.txt` restauré), voir [AUDIT_INTEGRITE.md](AUDIT_INTEGRITE.md).
