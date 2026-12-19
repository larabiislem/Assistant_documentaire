<div align="center">
  <img src="assets/usthbrain_logo.jpg" alt="USTHBrain Logo" width="180" style="border-radius: 32px;" />

  <h1>USTH<span style="color:#0E8FD1;"><em>Brain</em></span></h1>

  <p>
    <strong>Assistant documentaire RAG intelligent, vérifiable et sourcé</strong><br/>
    Université des Sciences et de la Technologie Houari Boumediene (<strong>USTHB</strong>) · Mini-Projet M2 RCR
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.9%2B-0B2559?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Framework-LangChain%200.3-1356B8?style=flat-square" alt="LangChain" />
    <img src="https://img.shields.io/badge/Vector%20Store-FAISS-0E8FD1?style=flat-square" alt="FAISS" />
    <img src="https://img.shields.io/badge/LLM-Gemma%204%2031B-3EC6FF?style=flat-square" alt="Gemma 4 31B" />
    <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/Benchmark-15%2F15%20(100%25)-10B981?style=flat-square" alt="Benchmark 100%" />
    <img src="https://img.shields.io/badge/Tests-28%20passed-0C7A5F?style=flat-square" alt="Pytest 28 passed" />
  </p>
</div>

---

## Présentation

**USTHBrain** est un assistant conversationnel basé sur une architecture **RAG hybride** construite avec **LangChain 0.3**, **FAISS** et **Gemma 4 31B**. Il répond **exclusivement** à partir du corpus documentaire officiel (10 documents Markdown + métadonnées), cite chaque source avec ses extraits textuels vérifiés, et **refuse clairement** toute question hors corpus afin d'éliminer les hallucinations.

### Points forts
- **Pipeline RAG orchestré avec LangChain** : `RecursiveCharacterTextSplitter`, `Document`, `FAISS`, `BM25Retriever`, `BaseRetriever`, `ChatOpenAI` et chaîne **LCEL** (`ChatPromptTemplate | RunnableLambda`).
- **Recherche hybride française** : vecteurs denses **TF-IDF (word 1-2 + char_wb 3-5) indexés dans FAISS** + recherche lexicale **`BM25Retriever`**, fusionnés par **RRF** (*Reciprocal Rank Fusion*), avec normalisation/stemming français, synonymes métier et diversification multi-documents.
- **Double garde-fou anti-hallucination** :
  1. *Refus pré-LLM* si le score maximal est inférieur au seuil calibré (`τ = 0.20`).
  2. *Prompt JSON strict + vérificateur post-LLM* contrôlant chaque `DOC-XXX` et chaque extrait verbatim (`exact_quote`) avant affichage.
- **Gestion des mises à jour & multi-documents** : priorise les notes de service récentes (ex. `DOC-010` fermant la bibliothèque le 3 octobre 2026 malgré les horaires habituels de `DOC-007`).
- **Interface chatbot moderne** : design clair aux couleurs du logo **USTHBrain** (bleu marine, bleu royal, cyan, or académique), bulles conversationnelles, sélecteur intégré des 15 questions de test (`Q01`–`Q15`), comparaison optionnelle *RAG vs Gemma 4 seul*, et accordéons d'extraits vérifiés.
- **Prêt pour Streamlit Community Cloud** : gestion automatique des secrets via `.env` en local et `st.secrets` en production.

---

## Architecture Technique

```mermaid
flowchart LR
    A["Corpus Officiel (10 .md UTF-16 LE + metadata.csv)"] --> B["Loader & Chunking Section-Aware\n(LangChain RecursiveCharacterTextSplitter)"]
    B --> C["39 LangChain Documents\n(métadonnées complètes)"]
    C --> D["FAISS Vectorstore\n(Embeddings TF-IDF word + char_wb)"]
    C --> E["BM25Retriever\n(Tokenizer & stemmer FR)"]
    Q["Question Étudiant"] --> F["HybridRetriever\n(Dense FAISS + BM25 + RRF)"]
    D --> F
    E --> F
    F --> G{"Seuil de pertinence\nscore ≥ 0.20 ?"}
    G -- "Non" --> R["Refus garanti pré-LLM :\nInformation non disponible"]
    G -- "Oui" --> H["Chaîne LangChain LCEL\nChatPromptTemplate | ChatOpenAI (Gemma 4 31B)"]
    H --> I["Vérificateur de citations\n& extraits verbatim"]
    I --> J["Interface Streamlit\nBulles + Pills DOC-XXX + Extraits"]
```

### Stack détaillée

| Couche | Technologies | Module |
|---|---|---|
| **Configuration & Secrets** | `python-dotenv`, `st.secrets`, `pydantic` | [`src/config.py`](src/config.py) |
| **Ingestion & Découpage** | Détection auto UTF-16 LE / UTF-8, `RecursiveCharacterTextSplitter`, parseur CSV résilient | [`src/loader.py`](src/loader.py) |
| **Indexation & Retrieval** | `langchain_core.documents.Document`, **`FAISS`** (`faiss-cpu`), **`BM25Retriever`** (`rank-bm25`), `scikit-learn`, `scipy`, RRF, `BaseRetriever` | [`src/retriever.py`](src/retriever.py) |
| **Client LLM** | **`ChatOpenAI`** (`langchain-openai`) connecté à `google/gemma-4-31B` (`https://app.ai-grid.io/v1`), streaming & retry JSON | [`src/llm_client.py`](src/llm_client.py) |
| **Orchestration & Vérification** | **LCEL** (`ChatPromptTemplate \| RunnableLambda`), gating pré-LLM, parsing JSON robuste, vérification des citations | [`src/rag_pipeline.py`](src/rag_pipeline.py) |
| **Évaluation** | Benchmark automatisé sur 15 questions (RAG vs LLM seul), export JSON/CSV | [`src/evaluator.py`](src/evaluator.py) |
| **Interface Web** | **Streamlit** (thème clair natif + CSS sur mesure, bulles conversationnelles, logo base64) | [`app.py`](app.py) |

---

## Résultats du Benchmark Réel

Exécution sur les **15 questions** de `corpus (1)/questions_test.csv` (`13` standard, `1` multi-documents, `1` hors sujet) avec **`google/gemma-4-31B`** et le backend **`langchain-faiss+bm25`** (source : [`eval/latest_results.json`](eval/latest_results.json)) :

| Métrique | Résultat USTHBrain (RAG) |
|---|---|
| **Overall Pass Rate** | **100.0% (15 / 15)** |
| **Retrieval Hit Rate** *(in-scope)* | **100.0% (14 / 14)** |
| **Citation Accuracy** *(in-scope)* | **100.0% (14 / 14)** |
| **Refusal Accuracy** *(hors sujet — Q14)* | **100.0% (1 / 1)** *(refus pré-LLM)* |
| **Multi-Document Recall** *(Q08 : DOC-010 + DOC-007)* | **100.0%** |
| **Keyword Grounding Score** | **87.7%** (`0.8771`) |
| **Latence moyenne RAG** | **1 865.7 ms** *(dont retrieval : **4.4 ms**)* |
| **Latence moyenne LLM seul** | **2 933.3 ms** |
| **Réponses fausses / inadéquates (LLM seul)** | **8 / 15** |

---

## Structure du Projet

```text
Assistant_documentaire/
├── app.py                         # Interface chatbot Streamlit moderne USTHBrain
├── assets/
│   └── usthbrain_logo.jpg         # Logo officiel du chatbot
├── .streamlit/
│   ├── config.toml                # Thème clair natif aligné sur la charte USTHBrain
│   └── secrets.toml.example       # Modèle de secrets pour Streamlit Cloud
├── corpus (1)/                    # Corpus officiel (lecture seule, non modifié)
│   ├── documents/                 # 10 documents Markdown (UTF-16 LE BOM)
│   ├── metadata.csv               # Métadonnées des documents (DOC-001 à DOC-010)
│   └── questions_test.csv         # 15 questions d'évaluation (Q01 à Q15)
├── src/
│   ├── __init__.py
│   ├── config.py                  # Configuration centrale (.env + st.secrets)
│   ├── loader.py                  # Chargement auto-encodage + RecursiveCharacterTextSplitter
│   ├── retriever.py               # Hybride LangChain FAISS + BM25Retriever + RRF
│   ├── llm_client.py              # Client Gemma 4 31B via LangChain ChatOpenAI
│   ├── rag_pipeline.py            # Chaîne LCEL + gating + vérificateur de citations
│   ├── evaluator.py               # Benchmark CLI 15 questions (RAG vs LLM seul)
│   ├── ui_theme.py                # Tokens & assets graphiques complémentaires
│   └── ui_components.py           # Composants UI modulaires
├── eval/
│   └── latest_results.json        # Derniers résultats du benchmark réel
├── tests/
│   ├── test_loader.py             # Tests du chargement, chunking & CSV résilient
│   ├── test_retriever.py          # Tests du retrieval hybride, Q08 multi-doc & Q14 hors sujet
│   └── test_rag_pipeline.py       # Tests du gating, JSON fencing, citations & sécurité clé
├── docs/
│   └── rapport_usthbrain.md       # Rapport académique M2 RCR
├── notebooks/
│   └── evaluation_rag.ipynb       # Notebook Jupyter d'analyse et de démonstration
├── .env.example                   # Modèle de variables d'environnement locales
├── .gitignore                     # Exclusion stricte de .env, secrets.toml et caches
├── requirements.txt               # Dépendances Python (LangChain, FAISS, Streamlit, etc.)
└── README.md
```

---

## Installation & Lancement Local

### Prérequis
- **Python 3.9+** *(Python 3.11 recommandé en production)*
- Une clé API OpenAI-compatible pour **`google/gemma-4-31B`** (`https://app.ai-grid.io/v1`)

### 1. Installer les dépendances
```bash
git clone https://github.com/<VOTRE_USERNAME>/<NOM_DU_REPO>.git
cd Assistant_documentaire
pip3 install -r requirements.txt
```

### 2. Configurer l'environnement (`.env`)
```bash
cp .env.example .env
```
Renseignez ensuite votre clé API dans `.env` :
```env
APP_NAME=USTHBrain
LLM_API_KEY=VOTRE_CLE_API
LLM_BASE_URL=https://app.ai-grid.io/v1
LLM_MODEL_NAME=google/gemma-4-31B
LLM_MODEL_ALIAS=chat
LLM_TIMEOUT_SECONDS=60
LLM_TEMPERATURE=0.1
CORPUS_DIR=corpus (1)
INDEX_DIR=.cache/index
EVAL_DIR=eval
TOP_K=5
HYBRID_ALPHA=0.55
REFUSAL_THRESHOLD=0.20
```

### 3. Lancer l'application Streamlit
```bash
python3 -m streamlit run app.py
```
L'interface s'ouvre automatiquement sur `http://localhost:8501`.

> **Astuce macOS** : si `streamlit` seul renvoie `command not found`, utilisez `python3 -m streamlit run app.py` (ou ajoutez `~/Library/Python/3.9/bin` à votre `PATH`).

---

## Tests & Évaluation

### Suite de tests unitaires (hors ligne, 0 appel réseau)
```bash
python3 -m pytest tests/ -v
```
Résultat actuel : **28 passed, 1 skipped, 0 failed** (validation du loader UTF-16 LE, du parseur CSV résilient, de la recherche hybride FAISS+BM25 sur `Q01`–`Q15`, du refus `Q14`, du vérificateur de citations et du masquage des clés API).

### Benchmark complet (RAG vs LLM seul)
```bash
python3 -m src.evaluator --output eval/latest_results.json
```
Option rapide sans la baseline LLM seul :
```bash
python3 -m src.evaluator --rag-only --output eval/latest_results.json
```

---

## Déploiement sur Streamlit Community Cloud

1. Poussez le dépôt sur GitHub (vérifiez que `.env` et `.streamlit/secrets.toml` sont bien absents de `git status`).
2. Sur [share.streamlit.io](https://share.streamlit.io), cliquez sur **New app**.
3. Configurez :
   - **Branch** : `main`
   - **Main file path** : `app.py`
   - **Python version** *(Advanced settings)* : **3.11**
4. Ouvrez **App Settings → Secrets** et collez le contenu de [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) avec votre vraie clé API :
   ```toml
   APP_NAME = "USTHBrain"
   LLM_API_KEY = "VOTRE_CLE_API"
   LLM_BASE_URL = "https://app.ai-grid.io/v1"
   LLM_MODEL_NAME = "google/gemma-4-31B"
   LLM_MODEL_ALIAS = "chat"
   CORPUS_DIR = "corpus (1)"
   ```

---

## Sécurité

- Aucune clé API n'est codée en dur dans le dépôt.
- `.env` et `.streamlit/secrets.toml` sont explicitement ignorés par [`.gitignore`](.gitignore).
- Les messages d'erreur LLM masquent automatiquement la clé via `masked_api_key()`.
- **Bonne pratique** : effectuez une rotation régulière de votre clé API et ne la partagez jamais dans une capture d'écran ou un commit public.

---

## Livrables Académiques (M2 RCR)

- **Code source & application fonctionnelle** : `app.py` + `src/`
- **Documentation** : `README.md`
- **Rapport (3 à 10 pages)** : [`docs/rapport_usthbrain.md`](docs/rapport_usthbrain.md)
- **Notebook d'évaluation** : [`notebooks/evaluation_rag.ipynb`](notebooks/evaluation_rag.ipynb)
- **Tests & résultats de benchmark** : `tests/` + [`eval/latest_results.json`](eval/latest_results.json)
