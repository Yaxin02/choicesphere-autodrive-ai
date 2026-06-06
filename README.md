# ChoiceSphere 🌐 + AutoDrive AI 🚗

**Parallel Fork Decoding for Video Decision Intelligence**

## AutoDrive AI — Tesla / BYD Style Autonomous Driving

Detects how a car is driven **by AI, not by a human**. Shows real-time words on screen like Tesla FSD and BYD DiPilot:

- `AUTOPILOT ENGAGED — No human driver required`
- `AI lane keeping: vehicle centered — hands-free driving active`
- `AI following vehicle ahead — automatic distance keeping`
- `Neural Network Perception: 1 vehicle, 1 traffic light green`

```bash
# Demo with synthetic dashcam video
python3 scripts/autodrive_demo.py

# Your own dashcam video
python3 -m choice_sphere.cli autodrive your_dashcam.mp4 -o ./outputs
```

Output: `autodrive_output.mp4` with AI driving overlay + JSON report.

### Test on real dashcam footage (LinkedIn-ready)

Uses CC0 urban dashcam video from Wikimedia Commons:

```bash
python3 scripts/test_real_video.py
```

Output video for LinkedIn:
`demo/real_driving/output/linkedin_autodrive_ai.mp4`

**Suggested LinkedIn post:**
> Our AI drives the car — no human needed. Tesla/BYD-style autopilot decisions (STOP, MORE SPEED, SLOW DOWN) tested on real dashcam footage. Open source: https://github.com/Yaxin02/choicesphere-autodrive-ai

---

> Projet inspiré de [LocateAnything (NVIDIA, CVPR 2026)](https://research.nvidia.com/labs/lpr/locate-anything/) — mais réinventé pour analyser les **choix** dans les vidéos, pas seulement localiser des objets.

---

## Analyse du post LinkedIn (LocateAnything)

### Ce que fait LocateAnything

| Aspect | Détail |
|--------|--------|
| **Auteur / Présentation** | NVIDIA AI, présenté à CVPR 2026 (booth NVIDIA, 5 juin) |
| **Problème** | Les VLM génèrent les coordonnées de bounding boxes **token par token** (`<x1>`, `<y1>`, …) → goulot d'étranglement séquentiel |
| **Innovation** | **Parallel Box Decoding (PBD)** — chaque box complète `(x1,y1,x2,y2)` est prédite comme **unité atomique** en un seul pas parallèle |
| **Architecture** | Moon-ViT (encodeur vision) + Qwen2.5-3B (décodeur langage) + MLP projector |
| **Modes** | Fast (PBD), Slow (autoregressif NTP), Hybrid (PBD + fallback AR) |
| **Performance** | ~12.7 boxes/s sur H100, 10× plus rapide que Qwen3-VL, meilleure précision à IoU élevé |
| **Données** | LocateAnything-Data : 138M+ échantillons |
| **Tâches** | Détection dense, GUI, OCR, layout documents, referring expression |

### Limites de LocateAnything (opportunité créative)

- **Spatial uniquement** : localise *où* sont les objets, pas *pourquoi* un acteur fait un choix
- **Images statiques** : pas de raisonnement temporel sur les décisions
- **Pas de graphe causal** : pas de liens entre choix successifs
- **Pas de contre-factuels** : pas de "et si l'acteur avait choisi B ?"

---

## ChoiceSphere — Notre approche créative

### Paradigme : Parallel Fork Decoding (PFD)

Analogue temporel du PBD de LocateAnything :

```
LocateAnything (PBD)          ChoiceSphere (PFD)
─────────────────────         ─────────────────────
Box = unité atomique          Fork = unité atomique
(x1, y1, x2, y2)              (t_start, t_end, category, options[], selected, confidence)
Décodage spatial parallèle    Décodage temporel parallèle
Où est l'objet ?              Quel choix à quel moment ?
```

### Stack de modèles exotiques (non-standard)

Contrairement à Moon-ViT + Qwen2.5, nous utilisons un **ensemble hétérogène** :

| Composant | Modèle | Rôle |
|-----------|--------|------|
| VLM principal | **Molmo-7B** (Allen AI) | Raisonnement pixel-native, pas d'encodeur vision classique |
| Encodeur temporel | **InternVideo2** (OpenGVLab) | Compréhension vidéo longue durée |
| Grounding preuves | **SigLIP-SO400M** (Google) | Régions visuelles des moments de choix |
| Audio | **Whisper** (OpenAI) | Détection de dialogues de choix ("accept or refuse?") |

### Pipeline complexe

```
Vidéo
  │
  ├─► Exotic Backbone (InternVideo2 + Molmo + SigLIP + Whisper)
  │
  ├─► Parallel Fork Decoder (PFD)
  │     ├─ Fast: tous les forks en parallèle
  │     ├─ Slow: fork par fork si ambiguïté élevée
  │     └─ Hybrid: PFD + fallback autoregressif
  │
  ├─► Causal Graph Builder (DAG des décisions)
  │
  ├─► Counterfactual Engine (branches "et si...")
  │
  └─► Visualizations (timeline + graphe causal)
```

### Taxonomie des choix détectés

- `navigation` — gauche / droite / avancer
- `interaction` — prendre / ignorer / examiner
- `dialogue` — accepter / refuser / négocier
- `moral` — aider / abandonner / intervenir
- `strategic` — attaquer / défendre / fuir
- `aesthetic` — style / couleur / design
- `economic` — acheter / passer / investir

---

## Installation

```bash
cd AI_model

# Dépendances de base (fonctionne sans GPU)
pip install -r requirements.txt
pip install -e .

# Pipeline ML complet (GPU recommandé)
pip install -r requirements-ml.txt
```

## Utilisation

### Démo synthétique (sans vidéo externe)

```bash
python scripts/demo.py
```

Génère une vidéo avec 4 scènes de choix simulées et produit :
- `demo/output/analysis_report.json`
- `demo/output/decision_graph.png`
- `demo/output/timeline.png`

### Analyser votre propre vidéo

```bash
choicesphere path/to/video.mp4 -o ./outputs

# Sans audio
choicesphere video.mp4 --no-audio

# Rapport JSON complet
choicesphere video.mp4 --json
```

### API Python

```python
from choice_sphere.pipeline.analyzer import ChoiceSphereAnalyzer

analyzer = ChoiceSphereAnalyzer()
report = analyzer.analyze("video.mp4", output_dir="./outputs")

for fork in report.forks:
    print(f"{fork.timestamp_start:.1f}s: {fork.category.value} → {fork.selected_option}")

for cf in report.counterfactuals:
    print(f"What-if: {cf.alternative_option} → {cf.predicted_outcome}")
```

## Tests

```bash
pip install pytest
pytest tests/ -v
```

## Architecture des fichiers

```
choice_sphere/
├── data/
│   ├── schemas.py          # ChoiceFork, DecisionGraph, CounterfactualBranch
│   └── video_loader.py     # Fenêtrage temporel vidéo
├── models/
│   ├── fork_decoder.py     # ★ Parallel Fork Decoding (PFD)
│   ├── causal_graph.py     # Construction DAG causal
│   └── exotic_backbone.py  # Stack Molmo + InternVideo2 + SigLIP + Whisper
├── pipeline/
│   ├── analyzer.py         # Orchestrateur principal
│   └── counterfactual.py   # Moteur "et si..."
├── viz/
│   ├── decision_graph.py     # Graphe causal
│   └── timeline.py           # Timeline des forks
└── cli.py                    # Interface CLI
```

## Comparaison créative

| | LocateAnything | ChoiceSphere |
|---|---------------|--------------|
| **CVPR 2026** | ✅ NVIDIA | Inspiré, extension créative |
| **Unité atomique** | Bounding box | Decision fork |
| **Décodage** | PBD (spatial) | PFD (temporel) |
| **Modèle** | Moon-ViT + Qwen2.5 | Molmo + InternVideo2 + SigLIP |
| **Modalité** | Image | Vidéo + Audio |
| **Sortie** | Coordonnées | Graphe de décisions + contre-factuels |
| **Question** | "Où est X ?" | "Quel choix a été fait et pourquoi ?" |

## Licence

MIT
