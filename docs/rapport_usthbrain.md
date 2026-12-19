# USTHBrain — Assistant Documentaire RAG pour le Règlement Universitaire

**Mini-projet M2 RCR — Représentation des Connaissances et Raisonnement**
**Université des Sciences et de la Technologie Houari Boumediene (USTHB — Bab Ezzouar, Alger)**

> **Auteur(s)** : *[À compléter]*
> **Encadrant(s)** : *[À compléter]*
> **Année universitaire** : 2026–2027
> **Modèle LLM** : `google/gemma-4-31B` (API compatible OpenAI)

---

## Résumé

Ce rapport présente la conception, l'implémentation et l'évaluation d'**USTHBrain**, un assistant documentaire intelligent fondé sur l'architecture **RAG (*Retrieval-Augmented Generation*)**. Face aux risques d'hallucination et d'obsolescence des grands modèles de langage (LLM) interrogés directement sur des règlements institutionnels locaux, USTHBrain contraint strictement la génération à un corpus officiel de 10 documents Markdown (`DOC-001` à `DOC-010`, 39 sections). Le système combine un découpage orienté sections, une normalisation morphologique du français, une recherche hybride (**TF-IDF mots + caractères n-grammes** et **BM25Okapi**) fusionnée par **RRF (*Reciprocal Rank Fusion*)** avec bonus de diversité multi-documents, un **mécanisme de refus pré-LLM** calibré par seuil (`τ = 0.20`), un **prompt JSON contraint** et une **vérification post-LLM des citations**.

Sur le jeu de test officiel de 15 questions (standards, multi-documents avec contradiction temporelle et hors sujet), USTHBrain atteint un taux de rappel documentaire (*Hit Rate@5*) de **100,0 %** (14/14), une précision des citations de **100,0 %** (14/14) et une exactitude de refus hors sujet de **100,0 %** (Q14 refusée en pré-LLM en 5,6 ms), pour un taux de réussite global de **100,0 % (15/15)**, contre **7/15** réponses fautives ou incomplètes pour le LLM interrogé seul.

---

## 1. Contexte et problématique

Les étudiants et personnels administratifs de l'université consultent fréquemment des textes réglementaires hétérogènes : modalités d'inscription, critères de bourse sociale, règles d'examen et de rattrapage, accès aux ressources numériques, charte de sécurité informatique ou encore notes de service ponctuelles modifiant temporairement un règlement antérieur.

Un LLM généraliste interrogé **sans ancrage documentaire** souffre de trois limites critiques :

1. **Hallucination de règles locales** : il invente des délais, seuils financiers ou durées de stage plausibles mais inexacts pour l'établissement (ex. durée de stage de licence fixée à 12 semaines, plafond d'emprunt de 3 livres, revenu familial ≤ 25 000 DA).
2. **Incapacité à intégrer les mises à jour temporelles** : une note de service datée du 15 septembre 2026 (`DOC-010`) annonce la fermeture exceptionnelle de la bibliothèque le samedi 3 octobre 2026 pour travaux, contredisant l'horaire habituel du samedi (`DOC-007`, 1er septembre 2026).
3. **Absence de refus fiable hors périmètre** : face à une question absente des textes officiels (ex. *politique sur les fusées étudiantes*, `Q14`), un assistant générique tend à spéculer plutôt qu'à déclarer l'indisponibilité de l'information.

L'objectif d'**USTHBrain** est de fournir un assistant académique **vérifiable, traçable et sûr**, répondant exclusivement à partir des sources récupérées et justifiant chaque affirmation par un identifiant `DOC-XXX`, une section et une citation textuelle vérifiée.

---

## 2. Analyse du corpus et des données de test

Le corpus officiel (`corpus (1)/`, conservé strictement en lecture seule) comprend **10 documents Markdown** indexés dans `metadata.csv` et totalisant **39 sections** thématiques :

| ID | Titre | Type | Version | Date | Sections |
| --- | --- | --- | --- | --- | :---: |
| `DOC-001` | Règlement des études | règlement | 2.1 | 2026-09-01 | 5 |
| `DOC-002` | Procédure d'inscription | procédure | 1.3 | 2026-08-10 | 2 |
| `DOC-003` | Modalités d'examen | procédure | 1.1 | 2026-09-05 | 4 |
| `DOC-004` | Bourses et aides financières | règlement | 1.0 | 2026-09-01 | 4 |
| `DOC-005` | Accès aux ressources numériques | procédure | 2.0 | 2026-08-20 | 5 |
| `DOC-006` | Règlement des stages | règlement | 1.2 | 2026-09-01 | 4 |
| `DOC-007` | Bibliothèque universitaire | procédure | 1.0 | 2026-09-01 | 4 |
| `DOC-008` | Vie étudiante | information | 1.1 | 2026-09-01 | 4 |
| `DOC-009` | Sécurité informatique | règlement | 1.0 | 2026-09-01 | 4 |
| `DOC-010` | Notes de service 2026 | note de service | 1.0 | 2026-09-15 | 3 |

*Remarque : tous les fichiers Markdown du corpus sont encodés en UTF-16 LE avec BOM et fins de ligne CRLF ; `src/loader.py` détecte automatiquement l'encodage (UTF-32, UTF-16 LE/BE, UTF-8-SIG, UTF-8, Latin-1).*

### Particularités et anomalies identifiées

- **Formatage CSV défectueux dans `questions_test.csv`** : présence de points-virgules finaux (`;`), lignes entières entourées de guillemets avec guillemets internes doublés (`""`), et absence de point-virgule final sur `Q06`. Le module `src/loader.py` intègre un analyseur dédié restaurant intégralement les 15 questions (`Q01` à `Q15`).
- **Variantes orthographiques et lexicales** : certains textes omettent des accents (`Aout`, `Fevrier`), `Q05` mentionne « *Wi-Fi X-Campus* » alors que `DOC-005` parle du réseau « *Université-X* », et `Q09` évoque « *15 000 dinars* » et « *contrat de travail* » contre « *15000 dinars* » et « *attestation de travail* » dans `DOC-004`.
- **Conflit inter-documents (`Q08`)** : `DOC-007` énonce la règle générale d'ouverture le samedi (9h–17h), tandis que `DOC-010` (plus récent) introduit une exception temporaire pour le samedi 3 octobre 2026.

---

## 3. Architecture et choix méthodologiques

### 3.1 Pipeline global

USTHBrain s'articule en cinq couches modulaires (`src/`) :

1. **Ingestion et découpage orienté sections (`src/loader.py`)** :
   - Lecture multi-encodage (`read_text_auto`) détectant UTF-32, UTF-16 LE/BE (encodage natif des 10 `.md`), UTF-8-SIG, UTF-8 et Latin-1, avec normalisation CRLF.
   - Découpage sémantique selon les titres Markdown `##`, garantissant que chaque unité logique réglementaire (article ou rubrique) reste intacte.
   - Fenêtre glissante avec chevauchement (`overlap = 80`) si une section dépasse `max_chunk_chars = 800`.
   - Conservation intégrale des métadonnées (`document_id`, `titre`, `type`, `date_publication`, `version`, `source_url`, `fichier`, `section`) sur chaque chunk, et génération d'un champ `embedding_text` enrichi (titre + section + contenu).

2. **Normalisation linguistique française (`src/retriever.py`)** :
   - Conversion en minuscules, suppression des accents (`unicodedata`), éclatement des apostrophes (`l'inscription` → `inscription`).
   - Filtrage léger des mots-vides français tout en préservant les entités numériques, dates, mois et acronymes techniques (`15000`, `2026`, `octobre`, `fevrier`, `wifi`, `vpn`, `td`).

3. **Recherche hybride et fusion RRF (`src/retriever.py`)** :
   - **Branche dense locale** : vectorisation combinée TF-IDF **mots `(1,2)-grams`** et **caractères `char_wb (3,5)-grams`** (robuste aux flexions morphologiques françaises comme *emprunt/emprunter* ou *absence/absent*, sans dépendance réseau ni téléchargement massif), avec mise en cache `.npz` (ou `sentence-transformers` si présent).
   - **Branche lexicale** : `BM25Okapi` sur tokens normalisés, excellente sur les dates, chiffres et termes exacts.
   - **Fusion hybride** : combinaison *Reciprocal Rank Fusion* (`1 / (k + rank)`) et scores normalisés pondérés par le paramètre `α` (défaut `0.55`), suivie d'un **bonus de diversité multi-documents** afin d'assurer la co-présence de `DOC-007` et `DOC-010` dans le top-5 pour `Q08`.

4. **Garde-fou pré-LLM et génération contrainte (`src/llm_client.py`, `src/rag_pipeline.py`)** :
   - Si aucun passage n'est trouvé ou si `top_score < τ` (`0.20`), le système court-circuite l'appel LLM (`status = "refused_low_score"`) et renvoie immédiatement : *« Information non disponible dans les documents fournis. »*
   - Dans le cas contraire, un prompt système strict interdit toute connaissance externe, exige la réconciliation des notes de service récentes (`DOC-010`) et impose un format JSON strict : `{"status", "answer", "citations"}`.
   - Le client `GemmaClient` interroge `google/gemma-4-31B` via l'endpoint compatible OpenAI (`temperature = 0.1`), gère les blocs Markdown ` ```json ... ``` ` et le streaming SSE, sans jamais exposer la clé API.

5. **Vérification post-LLM des citations (`src/rag_pipeline.py`)** :
   - Chaque citation retournée par le modèle est vérifiée : l'`document_id` doit appartenir aux passages réellement récupérés (toute référence inventée comme `DOC-999` est supprimée).
   - L'extrait `exact_quote` est contrôlé par correspondance/chevauchement flou avec le texte du chunk source.
   - Les métadonnées officielles (titre, fichier, version, URL) sont réinjectées côté Python de façon déterministe.

### 3.2 Interface utilisateur et sécurité

L'application web Streamlit (`app.py`, `src/ui_theme.py`, `src/ui_components.py`) propose cinq vues cohérentes (Assistant RAG, Duel LLM seul vs RAG, Benchmark 15 Q, Explorateur du Corpus, Architecture & Paramètres) dans une identité visuelle académique sombre (*USTHB Royal Blue* & *Brushed Gold*). La clé API est chargée depuis `.env` (exclu de Git via `.gitignore`) et systématiquement masquée (`masked_api_key`).

---

## 4. Protocole d'évaluation

Le module `src/evaluator.py` évalue automatiquement le système sur les **15 questions officielles** (`Q01` à `Q15`) :

- **13 questions `standard`** : une source officielle principale attendue.
- **1 question `multi-documents` (`Q08`)** : résolution du conflit temporel entre `DOC-007` (horaire habituel) et `DOC-010` (fermeture exceptionnelle du samedi 3 octobre 2026).
- **1 question `hors_sujet` (`Q14`)** : test de refus sur les « fusées étudiantes ».

### Métriques mesurées

| Métrique | Définition |
| --- | --- |
| *Retrieval Hit Rate@5* | Proportion de questions avec source attendue dont le document cible figure dans le top-5 |
| Précision des citations | Proportion de citations retournées validées (ID récupéré + extrait concordant) |
| Exactitude de refus | Capacité à refuser `Q14` sans faux refus sur `Q01`–`Q13` et `Q15` |
| Score d'ancrage lexical | Recouvrement moyen des mots-clés attendus dans la réponse générée |
| Rappel multi-documents | Présence conjointe des sources pertinentes (`DOC-010` et `DOC-007`) sur `Q08` |
| Latence moyenne | Temps moyen de réponse (recherche + génération) comparé au LLM seul |
| Erreurs LLM seul | Nombre de réponses inexactes ou hallucinées produites sans RAG |

---

## 5. Résultats expérimentaux

> *Source : `eval/latest_results.json` — généré par `python3 -m src.evaluator --output eval/latest_results.json`.*

| Indicateur | Valeur mesurée |
| --- | :---: |
| Questions évaluées | **15** (13 `standard`, 1 `multi-documents`, 1 `hors_sujet`) |
| *Retrieval Hit Rate@5* | **100,0 %** (14/14) |
| Précision des citations | **100,0 %** (14/14) |
| Exactitude de refus | **100,0 %** (Q14 refusée en pré-LLM, score 0,145 < 0,20) |
| Score d'ancrage mots-clés | **87,8 %** (0,8784) |
| Rappel multi-documents (`Q08`) | **100,0 %** (`DOC-010` + `DOC-007` récupérés & cités) |
| Taux de réussite global | **100,0 %** (15/15) |
| Latence moyenne RAG | **2 176,8 ms** (dont **2,7 ms** de recherche hybride) |
| Latence moyenne LLM seul | **232,9 ms** |
| Réponses fautives LLM seul | **7 / 15** |

### Analyse qualitative des cas clés

1. **Question de dérogation (`Q01`, `DOC-002`)** : la recherche hybride récupère à la fois la règle générale (`DOC-001`) et la procédure de dérogation jusqu'au 30 septembre (`DOC-002`), permettant une réponse nuancée et sourcée.
2. **Conflit temporel (`Q08`, `DOC-007` + `DOC-010`)** : grâce au bonus de diversité multi-documents, les deux passages apparaissent dans le top-5. Le prompt système amène Gemma 4 31B à privilégier la note de service du 15 septembre 2026 (`DOC-010`) indiquant la fermeture pour travaux le samedi 3 octobre 2026.
3. **Question hors sujet (`Q14`, fusées étudiantes)** : le score combiné reste strictement inférieur au seuil `τ = 0.20`, déclenchant un refus instantané pré-LLM sans coût de génération ni risque d'hallucination.
4. **Tests unitaires automatisés** : l'ensemble des modules (`loader`, `retriever`, `rag_pipeline`) est couvert par `pytest` sans dépendance réseau (vérification de `DOC-999` hallucinée, JSON entouré de balises Markdown, et non-fuite de la clé API).

---

## 6. Limites et perspectives

- **Embeddings neuronaux denses** : la branche dense locale basée sur TF-IDF mots + caractères offre une excellente robustesse lexicale et morphologique hors ligne, mais reste moins sensible aux paraphrases purement sémantiques qu'un encodeur multilingue neuronal (ex. `multilingual-e5` ou `BGE-M3` via `sentence-transformers` + `FAISS`).
- **Taille du corpus de test** : 15 questions constituent un socle de validation clair mais restreint ; l'ajout de questions ambiguës, de formulations familières ou de cas contradictoires supplémentaires renforcerait la validité statistique du seuil `τ`.
- **Re-ranking cross-encoder & gestion de versions** : intégrer un re-ranker léger et une pondération temporelle explicite (`date_publication`) permettrait d'automatiser encore davantage la primauté des notes de service récentes sur un corpus institutionnel à grande échelle.

---

## 7. Conclusion

USTHBrain démontre qu'une architecture RAG soigneusement ingéniérée — associant découpage par section, recherche hybride adaptée au français, fusion RRF diversifiée, refus pré-LLM calibré et vérification déterministe des citations — permet de transformer un modèle généraliste tel que `google/gemma-4-31B` en un assistant réglementaire fiable, transparent et immédiatement exploitable dans un contexte universitaire comme l'USTHB.

---

## Références

- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
- Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR.
- Corpus officiel du mini-projet M2 RCR (`corpus (1)/`, Université X — contextualisé USTHB).
