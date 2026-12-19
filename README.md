# USTHBrain — Assistant Documentaire RAG (M2 RCR · USTHB)

**USTHBrain** est un assistant documentaire intelligent basé sur une architecture **RAG (Retrieval-Augmented Generation)** conçu dans le cadre du mini-projet **M2 RCR** à l'**Université des Sciences et de la Technologie Houari Boumediene (USTHB — Bab Ezzouar, Alger)**.

> *« Réponses vérifiées, sources citées, zéro hallucination. »*

L'application répond aux questions des étudiants et du personnel administratif **uniquement** à partir des 10 documents réglementaires officiels du corpus (`corpus (1)/`), cite explicitement les identifiants `DOC-XXX`, sections et extraits vérifiés, réconcilie les mises à jour multi-documents (ex. `DOC-010` primant sur `DOC-007` pour le samedi 3 octobre 2026), et refuse proprement toute question hors périmètre.

---

## Architecture générale

```text
Question utilisateur
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Normalisation française (minuscules, sans accents,     │
│  apostrophes, mots-vides légers, conservation chiffres) │
└───────────────────────────┬─────────────────────────────┘
                            │
          ┌─────────────────┴─────────────────┐
          ▼                                   ▼
┌──────────────────────┐            ┌──────────────────────┐
│  Recherche Dense     │            │  Recherche Lexicale  │
│  TF-IDF mots (1,2)   │            │  BM25Okapi           │
│  + char_wb (3,5)     │            │  (tokens normalisés) │
└──────────┬───────────┘            └──────────┬───────────┘
           └─────────────────┬─────────────────┘
                             ▼
            ┌────────────────────────────────┐
            │  Fusion hybride (RRF + α)      │
            │  + bonus diversité multi-docs  │
            └────────────────┬───────────────┘
                             ▼
                  Score top-1 < τ (0.20) ?
                   ├── Oui ──► Refus pré-LLM immédiat :
                   │           « Information non disponible
                   │             dans les documents fournis. »
                   └── Non ──► Prompt strict + Top-K passages
                                       │
                                       ▼
                        ┌─────────────────────────────┐
                        │  LLM : google/gemma-4-31B   │
                        │  (API compatible OpenAI,    │
                        │   sortie JSON contrainte)   │
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │  Vérificateur de citations  │
                        │  (IDs valides + extraits)   │
                        └──────────────┬──────────────┘
                                       ▼
                     Réponse sourcée / Refus vérifié
```

---

## Structure du projet

```text
Assistant_documentaire/
├── app.py                        # Interface web Streamlit (5 vues)
├── requirements.txt              # Dépendances Python (>= 3.9)
├── .env.example                  # Gabarit de configuration (sans secret)
├── .gitignore                    # Exclut .env, .cache/, __pycache__, etc.
├── corpus (1)/                   # Corpus officiel en lecture seule (10 docs, 15 Q)
│   ├── documents/                # 01_reglement_etudes.md ... 10_notes_service_2026.md
│   ├── metadata.csv              # Métadonnées DOC-001..DOC-010
│   └── questions_test.csv        # Jeu de test Q01..Q15
├── src/
│   ├── config.py                 # Paramètres, .env, masquage de clé API
│   ├── loader.py                 # Chargement Markdown, chunking par section, CSV robuste
│   ├── retriever.py              # Index hybride Dense + BM25 + RRF + diversité multi-doc
│   ├── llm_client.py             # Client OpenAI-compatible Gemma 4 31B (chat + SSE stream)
│   ├── rag_pipeline.py           # Pipeline RAG, gating, JSON strict, vérification citations
│   ├── evaluator.py              # Évaluateur automatisé des 15 questions (CLI + JSON)
│   ├── ui_theme.py               # Thème Midnight Academic Luxury & logo SVG USTHBrain
│   └── ui_components.py          # Composants Streamlit & graphiques Plotly
├── tests/
│   ├── test_loader.py            # Tests métadonnées, découpage, parsing CSV
│   ├── test_retriever.py         # Tests normalisation FR, rappel Q01–Q15, refus Q14
│   └── test_rag_pipeline.py      # Tests RAG avec mock LLM (zéro réseau)
├── eval/
│   └── latest_results.json       # Résultats d'évaluation générés par src.evaluator
├── docs/
│   └── rapport_usthbrain.md      # Rapport académique M2 RCR prêt pour export PDF
└── notebooks/
    └── evaluation_rag.ipynb      # Notebook d'analyse et visualisation des métriques
```

---

## Fonctionnalités de l'application (`app.py`)

1. **Assistant RAG** : chat sourcé avec barre de confiance, latences détaillées (`retrieval` + `LLM`), badges `DOC-XXX · § Section · vX.Y`, cartes d'extraits vérifiés, carte de refus dédiée, trace de recherche hybride dépliable et export Markdown.
2. **Duel : LLM seul vs RAG** : comparaison côte à côte entre **Gemma 4 31B seul** (sans corpus) et **USTHBrain (RAG contraint)** sur des scénarios pièges (`Q01`, `Q08`, `Q09`, `Q14`) ou une question libre.
3. **Benchmark & Évaluation (15 Q)** : KPI exécutifs, graphiques interactifs Plotly (précision par type, latences par question), tableau filtrable, inspecteur par question et lancement direct d'une nouvelle évaluation.
4. **Explorateur du Corpus** : bibliothèque des 10 documents officiels, lecture du Markdown brut et des passages découpés, simulateur interactif de recherche hybride avec visualisation du seuil de refus `τ`.
5. **Architecture & Paramètres** : réglage en direct de `Top-K`, `α` (Dense vs BM25), `τ` (seuil de refus), température LLM, reconstruction du cache d'index et diagnostic en temps réel de l'API Gemma 4 31B (clé toujours masquée).

---

## Installation

### Prérequis
- Python **3.9+** (testé sous Python 3.9.6 sur macOS)
- Accès à une clé API compatible OpenAI (endpoint `https://app.ai-grid.io/v1`, modèle `google/gemma-4-31B`)

### Mise en place

```bash
# 1. Se placer dans le dossier du projet
cd /Users/larabiislam/Desktop/M2/RCR/Assistant_documentaire

# 2. (Optionnel) Créer et activer un environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# 3. Installer les dépendances
pip3 install -r requirements.txt
```

---

## Configuration (`.env`)

Copiez le gabarit `.env.example` vers `.env` puis renseignez votre clé API personnelle :

```bash
cp .env.example .env
```

Variables principales :

| Variable | Description | Valeur par défaut |
| --- | --- | --- |
| `APP_NAME` | Nom affiché dans l'interface | `USTHBrain` |
| `LLM_API_KEY` | Clé API (ne **jamais** commiter `.env`) | `YOUR_API_KEY_HERE` |
| `LLM_BASE_URL` | URL de base OpenAI-compatible | `https://app.ai-grid.io/v1` |
| `LLM_MODEL_NAME` | Identifiant du modèle | `google/gemma-4-31B` |
| `LLM_MODEL_ALIAS` | Alias optionnel | `chat` |
| `LLM_TIMEOUT_SECONDS` | Timeout HTTP en secondes | `60` |
| `LLM_TEMPERATURE` | Température de génération RAG | `0.1` |
| `CORPUS_DIR` | Dossier du corpus officiel | `corpus (1)` |
| `INDEX_DIR` | Cache local de l'index vectoriel | `.cache/index` |
| `EVAL_DIR` | Dossier des rapports d'évaluation | `eval` |

> **Sécurité** : le fichier `.env` est exclu du suivi Git via `.gitignore`. La fonction `masked_api_key()` masque systématiquement la clé dans l'interface et les logs.

---

## Utilisation

### Lancer l'application Streamlit

```bash
streamlit run app.py
```

Par défaut, l'interface est accessible sur `http://localhost:8501`.

### Exécuter la suite de tests unitaires

Les tests n'effectuent **aucun appel réseau** (un client LLM simulé est utilisé pour `test_rag_pipeline.py`) :

```bash
python3 -m pytest tests/ -v
```

### Lancer l'évaluation automatisée sur les 15 questions

```bash
# Évaluation complète (RAG + comparaison LLM seul)
python3 -m src.evaluator --output eval/latest_results.json

# Mode rapide (RAG uniquement)
python3 -m src.evaluator --output eval/latest_results.json --rag-only
```

### Explorer le notebook d'analyse

```bash
jupyter notebook notebooks/evaluation_rag.ipynb
```

---

## Dépannage

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| `ModuleNotFoundError` | Dépendances non installées dans l'interpréteur actif | Vérifier `which python3` et relancer `pip3 install -r requirements.txt` |
| Erreur HTTP 401 / « Clé non configurée » | `.env` absent ou `LLM_API_KEY` invalide | Vérifier `.env` et tester via **Architecture & Paramètres → Diagnostic API** |
| Timeout lors d'une réponse | Charge réseau ou API distante lente | Augmenter `LLM_TIMEOUT_SECONDS` (ex. `90`) dans `.env` |
| Index obsolète | Paramètres ou documents modifiés | Cliquer sur **Reconstruire l'index** dans l'interface ou supprimer `.cache/index` |
| Graphiques absents dans *Benchmark* | `eval/latest_results.json` non généré | Exécuter `python3 -m src.evaluator --output eval/latest_results.json` |

---

## Livrables M2 RCR

- Application interactive **USTHBrain** (`app.py`, `src/ui_theme.py`, `src/ui_components.py`)
- Moteur RAG hybride & vérificateur de citations (`src/loader.py`, `src/retriever.py`, `src/llm_client.py`, `src/rag_pipeline.py`, `src/evaluator.py`)
- Suite de tests automatisés (`tests/test_loader.py`, `tests/test_retriever.py`, `tests/test_rag_pipeline.py`)
- Rapport académique prêt pour export PDF : [`docs/rapport_usthbrain.md`](docs/rapport_usthbrain.md)
- Notebook d'évaluation et visualisation : [`notebooks/evaluation_rag.ipynb`](notebooks/evaluation_rag.ipynb)
- Résultats de benchmark : `eval/latest_results.json`
