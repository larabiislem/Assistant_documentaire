from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS as LangChainFAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings as LCEmbeddings
from langchain_core.retrievers import BaseRetriever as LCBaseRetriever
from pydantic import BaseModel, ConfigDict, Field

from src.loader import Chunk

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - fallback when dependency missing
    BM25Okapi = None  # type: ignore[assignment]

try:
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:  # pragma: no cover - fallback when dependency missing
    sparse = None  # type: ignore[assignment]
    TfidfVectorizer = None  # type: ignore[assignment]

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:
    faiss = None  # type: ignore[assignment]


FRENCH_STOPWORDS: Set[str] = {
    "a", "au", "aux", "avec", "ce", "ces", "cet", "cette", "d", "dans", "de",
    "des", "du", "elle", "elles", "en", "est", "et", "etaient", "etait", "ete",
    "etre", "eux", "il", "ils", "j", "je", "l", "la", "le", "les", "leur",
    "leurs", "lui", "m", "ma", "mais", "me", "mes", "moi", "mon", "n", "ne",
    "nos", "notre", "nous", "on", "ou", "par", "pas", "peut", "peuvent",
    "pour", "puis", "qu", "quand", "que", "quel", "quelle", "quelles", "quels",
    "qui", "s", "sa", "se", "sera", "seront", "ses", "si", "son", "sont",
    "sous", "sur", "t", "ta", "te", "tes", "toi", "ton", "tous", "tout",
    "toute", "toutes", "tu", "un", "une", "vos", "votre", "vous", "y",
    "avoir", "ayant", "faire", "fait", "faut", "dois", "doit", "doivent",
    "sauf", "est-il", "est-elle", "peut-il", "peut-elle", "puis-je", "qu'est",
    "c'est", "donc", "car", "ni", "or", "tres", "plus", "moins", "comme",
    "aussi", "meme", "autre", "autres", "quelque", "quelques", "chaque",
    "entre", "vers", "chez", "depuis", "pendant", "apres", "avant", "contre",
    "lors", "alors", "ainsi", "comment", "combien", "pourquoi", "quoi", "dont",
    "celui", "celle", "ceux", "celles", "ici", "la-bas", "rien", "toutefois",
    "concernant", "passe", "lieu", "etre", "suis", "es", "sommes", "etes",
    "aller", "va", "vont", "mis", "cas", "fin", "part", "avoir",
    "l'", "d'", "n'", "s'", "j'", "m'", "t'", "c'", "qu'",
    # Light question boilerplate
    "politique", "sujet", "question", "information", "informations", "savoir",
    "possible", "permis", "autorise", "droits", "regle", "regles",
}

# Keep high-signal terms even if they look short or stopword-adjacent
PROTECTED_TERMS: Set[str] = {
    "non", "oui", "jamais", "sans", "td", "tp", "cm", "vpn", "wifi", "xcampus",
    "progres", "phishing", "an", "ans", "jour", "jours", "heure", "heures",
    "mois", "dinar", "dinars", "note", "zero", "0", "3", "10", "11", "12",
    "15", "16", "20", "21", "30", "40", "48", "60", "2026", "15000", "passe",
}

# Light suffix stripping ordered longest-first for French administrative vocabulary
_FRENCH_SUFFIXES: Tuple[str, ...] = (
    "issements", "issement", "isations", "isation", "ations", "ation",
    "ements", "ement", "itions", "ition", "ments", "ment", "ences", "ence",
    "ances", "ance", "ables", "able", "ibles", "ible", "aires", "aire",
    "iques", "ique", "euses", "euse", "eurs", "eur", "ions", "ion",
    "ants", "ant", "ents", "ent", "ees", "ers", "ies", "ier", "ire",
    "ois", "aux", "eaux", "eau", "es", "ee", "er", "ir", "it", "is",
    "ie", "e", "s",
)

# Domain synonym hints used strictly for light query expansion in lexical matching
_DOMAIN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "livre": ("document", "ouvrage"),
    "livres": ("document", "documents"),
    "courriel": ("email", "mail", "message"),
    "email": ("courriel", "mail"),
    "mail": ("courriel", "email"),
    "absent": ("absence",),
    "absente": ("absence",),
    "inscrire": ("inscription", "derogation"),
    "inscris": ("inscription", "derogation"),
    "inscription": ("derogation",),
    "inscrit": ("inscription",),
    "inscrite": ("inscription",),
    "emprunter": ("emprunt",),
    "emprunte": ("emprunt",),
    "stage": ("stages",),
    "bourse": ("bourses",),
    "perdu": ("perte",),
    "perdre": ("perte",),
    "ouvert": ("horaire", "horaires", "ouverte"),
    "ouverte": ("horaire", "horaires", "ouvert"),
    "ferme": ("fermee", "horaire", "horaires", "travaux"),
    "fermee": ("ferme", "horaire", "horaires", "travaux"),
    "horaire": ("horaires", "ouvert", "ferme"),
    "mot": ("passe",),
    "mdp": ("mot", "passe"),
    "salarie": ("travail", "contrat"),
    "salaire": ("revenu", "travail"),
    "justifier": ("justificatif", "justifiee"),
    "justifie": ("justificatif", "justifiee"),
    "medical": ("certificat", "sante"),
}

_APOSTROPHE_RE = re.compile(r"['’`ʼ´]")
_THOUSANDS_RE = re.compile(r"\b(\d{1,3})[\s\u00a0\u202f](\d{3})\b")
_HYPHEN_COMPOUND_RE = re.compile(r"\b(wi)-?(fi)\b", flags=re.IGNORECASE)
_XCAMPUS_RE = re.compile(r"\b(x)-(campus)\b", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def strip_accents(text: str) -> str:
    """Lowercase text and strip Latin diacritics while keeping ASCII letters/digits."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_french_text(text: str) -> str:
    """Normalize French administrative text for tokenization and TF-IDF."""
    cleaned = strip_accents(text)
    cleaned = _HYPHEN_COMPOUND_RE.sub(r"\1\2", cleaned)
    cleaned = _XCAMPUS_RE.sub(r"\1\2", cleaned)
    # Collapse spaced French thousands like "15 000" -> "15000"
    cleaned = _THOUSANDS_RE.sub(r"\1\2", cleaned)
    # Split French elisions ("l'inscription" -> "l inscription")
    cleaned = _APOSTROPHE_RE.sub(" ", cleaned)
    # Replace punctuation/hyphens with spaces while preserving alphanumerics
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def french_stem(token: str) -> str:
    """Conservative French stemmer preserving numbers, acronyms, and short tokens."""
    if not token or token.isdigit() or len(token) <= 3:
        return token
    if token in {"wifi", "xcampus", "progres", "phishing", "vpn", "td", "tp"}:
        return token
    # Handle common irregular/administrative roots
    if token.startswith("inscri"):
        return "inscri"
    if token.startswith("emprunt"):
        return "emprunt"
    if token.startswith("absen"):
        return "absen"
    if token.startswith("justifi"):
        return "justifi"
    if token.startswith("bours"):
        return "bours"
    if token.startswith("horair"):
        return "horair"
    if token.startswith("bibliothequ"):
        return "bibliothequ"
    if token.startswith("rattrap"):
        return "rattrap"
    if token.startswith("derogat"):
        return "derogat"
    if token.startswith("ferm"):
        return "ferm"
    if token.startswith("ouvert") or token.startswith("ouvr"):
        return "ouvr"
    if token.startswith("etudiant"):
        return "etudiant"
    if token.startswith("universit"):
        return "universit"
    if token.startswith("scolar"):
        return "scolar"
    if token.startswith("examin") or token.startswith("examen"):
        return "examen"
    if token.startswith("evaluat"):
        return "evaluat"
    if token.startswith("retabliss"):
        return "retabl"
    if token.startswith("appareil"):
        return "appareil"
    if token.startswith("document"):
        return "document"
    if token.startswith("stag"):
        return "stag"
    if token.startswith("travau") or token.startswith("travail"):
        return "trav"
    if token.startswith("complement"):
        return "complement"
    if token.startswith("salar"):
        return "salar"
    if token.startswith("courriel"):
        return "courriel"
    if token.startswith("securit"):
        return "securit"
    if token.startswith("suspension") or token.startswith("suspend"):
        return "suspend"
    if token.startswith("moyenn"):
        return "moyenn"
    if token.startswith("dinar"):
        return "dinar"

    for suffix in _FRENCH_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize_french(
    text: str,
    remove_stopwords: bool = True,
    apply_stemming: bool = True,
    keep_numbers: bool = True,
) -> List[str]:
    """Tokenize French text with optional stopword removal and light stemming."""
    norm = normalize_french_text(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok.isdigit():
            if keep_numbers:
                tokens.append(tok)
            continue
        if len(tok) <= 1 and tok not in PROTECTED_TERMS:
            continue
        if remove_stopwords and tok in FRENCH_STOPWORDS and tok not in PROTECTED_TERMS:
            continue
        tokens.append(french_stem(tok) if apply_stemming else tok)
    return tokens


def _tokenize_raw_content(text: str) -> List[str]:
    """Return unstemmed content tokens (for readable matched_terms display)."""
    return tokenize_french(text, remove_stopwords=True, apply_stemming=False, keep_numbers=True)


def _expand_query_tokens(raw_tokens: List[str], stemmed_tokens: List[str]) -> List[str]:
    """Add light domain synonyms only when a query token is in the synonym map."""
    expanded = list(stemmed_tokens)
    seen = set(expanded)
    for raw in raw_tokens:
        for syn in _DOMAIN_SYNONYMS.get(raw, ()):
            stem_syn = french_stem(syn)
            if stem_syn not in seen:
                expanded.append(stem_syn)
                seen.add(stem_syn)
    return expanded


def _corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    """Stable hash of chunk IDs and embedding texts for cache invalidation."""
    h = hashlib.sha256()
    for ch in chunks:
        h.update(ch.chunk_id.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
        h.update(ch.embedding_text.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:16]


class RetrievedChunk(BaseModel):
    """A single chunk returned by HybridRetriever with full scoring trace."""

    chunk: Chunk
    dense_score: float = Field(ge=0.0, le=1.0)
    bm25_score: float = Field(ge=0.0, le=1.0)
    rrf_score: float = Field(ge=0.0)
    combined_score: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)
    matched_terms: List[str] = Field(default_factory=list)


class _HybridTfidfEmbeddings(LCEmbeddings):
    """LangChain Embeddings adapter using L2-normalized word + char_wb TF-IDF vectors."""

    def __init__(self, word_vectorizer: Any, char_vectorizer: Any) -> None:
        self._word_vectorizer = word_vectorizer
        self._char_vectorizer = char_vectorizer
        self._word_weight = math.sqrt(0.78)
        self._char_weight = math.sqrt(0.22)

    def _encode_pair(self, stemmed_texts: List[str], raw_texts: List[str]) -> List[List[float]]:
        w_dense = self._word_vectorizer.transform(stemmed_texts).toarray().astype(np.float32) * self._word_weight
        c_dense = self._char_vectorizer.transform(raw_texts).toarray().astype(np.float32) * self._char_weight
        combined = np.hstack([w_dense, c_dense])
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (combined / norms).astype(np.float32).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        stemmed = [" ".join(tokenize_french(t, remove_stopwords=True, apply_stemming=True)) for t in texts]
        raw = [" ".join(_tokenize_raw_content(t)) for t in texts]
        return self._encode_pair(stemmed, raw)

    def embed_query(self, text: str) -> List[float]:
        orig = tokenize_french(text, remove_stopwords=True, apply_stemming=True)
        raw_toks = _tokenize_raw_content(text)
        if not orig:
            orig = tokenize_french(text, remove_stopwords=False, apply_stemming=True)
        if not raw_toks:
            raw_toks = tokenize_french(text, remove_stopwords=False, apply_stemming=False)
        expanded = _expand_query_tokens(raw_toks, orig)
        return self._encode_pair([" ".join(expanded)], [" ".join(raw_toks)])[0]


def chunk_to_lc_document(chunk: Chunk) -> LCDocument:
    """Convert a corpus Chunk into a LangChain Document preserving all metadata."""
    return LCDocument(
        page_content=chunk.embedding_text or f"{chunk.titre} {chunk.section} {chunk.content}",
        metadata={
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "titre": chunk.titre,
            "type": chunk.type,
            "date_publication": chunk.date_publication,
            "version": chunk.version,
            "source_url": chunk.source_url,
            "fichier": chunk.fichier,
            "section": chunk.section,
            "chunk_index": chunk.chunk_index,
        },
    )


class _LangChainHybridAdapter(LCBaseRetriever):
    """LangChain BaseRetriever exposing HybridRetriever inside LCEL pipelines."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hybrid: Any
    top_k: int = 5
    alpha: float = 0.55
    diversify_docs: bool = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[LCDocument]:
        _ = run_manager
        results = self.hybrid.retrieve(
            query=query,
            top_k=self.top_k,
            alpha=self.alpha,
            diversify_docs=self.diversify_docs,
        )
        docs: List[LCDocument] = []
        for item in results:
            doc = chunk_to_lc_document(item.chunk)
            doc.metadata["combined_score"] = item.combined_score
            doc.metadata["dense_score"] = item.dense_score
            doc.metadata["bm25_score"] = item.bm25_score
            doc.metadata["rrf_score"] = item.rrf_score
            doc.metadata["rank"] = item.rank
            doc.metadata["matched_terms"] = list(item.matched_terms)
            docs.append(doc)
        return docs


class HybridRetriever:
    """Hybrid Dense (TF-IDF word+char_wb cosine) + Lexical (BM25Okapi) retriever.

    Uses a fast, deterministic, zero-network vector engine by default so USTHBrain
    works offline and instantaneously on Python 3.9+. Optionally supports an
    already-installed ``sentence-transformers`` model when explicitly requested.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        index_dir: Optional[Path] = None,
        embedding_backend: str = "auto",
        rrf_k: int = 30,
    ) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.index_dir: Optional[Path] = Path(index_dir) if index_dir else None
        self.embedding_backend: str = embedding_backend
        self.rrf_k: int = rrf_k

        self._active_backend: str = "tfidf-hybrid-word-char"
        self._fingerprint: str = _corpus_fingerprint(self.chunks)

        # Lexical structures
        self._doc_tokens: List[List[str]] = []
        self._doc_raw_tokens: List[List[str]] = []
        self._doc_token_sets: List[Set[str]] = []
        self._doc_raw_token_map: List[Dict[str, str]] = []
        self._bm25: Any = None
        self._idf_map: Dict[str, float] = {}
        self._doc_freq: Counter[str] = Counter()
        self._avg_doc_len: float = 1.0
        self._max_idf: float = 1.0

        # Dense TF-IDF vectorizers and normalized dense matrix
        self._word_vectorizer: Any = None
        self._char_vectorizer: Any = None
        self._word_matrix: Any = None
        self._char_matrix: Any = None
        self._dense_matrix: Optional[np.ndarray] = None
        self._faiss_index: Any = None
        self._lc_documents: List[LCDocument] = []
        self._lc_embeddings: Optional[_HybridTfidfEmbeddings] = None
        self._lc_vectorstore: Optional[LangChainFAISS] = None
        self._lc_bm25: Optional[BM25Retriever] = None
        self._st_model: Any = None

        self._indexed: bool = False
        self.build_index(force=False)

    def _cache_paths(self) -> Optional[Tuple[Path, Path]]:
        if not self.index_dir:
            return None
        return (
            self.index_dir / f"dense_{self._fingerprint}.npz",
            self.index_dir / f"meta_{self._fingerprint}.json",
        )

    def _build_corpus_texts(self) -> Tuple[List[str], List[str]]:
        """Return (stemmed_content_texts, normalized_raw_texts) for each chunk."""
        stemmed_texts: List[str] = []
        raw_texts: List[str] = []
        for ch in self.chunks:
            base = ch.embedding_text or f"{ch.titre} {ch.section} {ch.content}"
            stems = tokenize_french(base, remove_stopwords=True, apply_stemming=True)
            raw_content = _tokenize_raw_content(base)
            self._doc_tokens.append(stems)
            self._doc_raw_tokens.append(raw_content)
            self._doc_token_sets.append(set(stems))
            # Map stem -> representative unstemmed token for readable explanations
            stem_to_raw: Dict[str, str] = {}
            for rt in raw_content:
                st = french_stem(rt)
                stem_to_raw.setdefault(st, rt)
            self._doc_raw_token_map.append(stem_to_raw)
            stemmed_texts.append(" ".join(stems))
            raw_texts.append(" ".join(raw_content))
        return stemmed_texts, raw_texts

    def _compute_corpus_stats(self) -> None:
        n_docs = max(len(self._doc_tokens), 1)
        self._doc_freq = Counter()
        total_len = 0
        for toks in self._doc_tokens:
            total_len += len(toks)
            for t in set(toks):
                self._doc_freq[t] += 1
        self._avg_doc_len = max(total_len / n_docs, 1.0)
        self._idf_map = {
            term: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            for term, df in self._doc_freq.items()
        }
        # Out-of-vocabulary terms receive the maximum specificity IDF
        self._max_idf = math.log(n_docs + 1.0) + 1.0

    def _fallback_bm25_scores(self, query_tokens: List[str]) -> np.ndarray:
        """Pure-NumPy BM25Okapi fallback if rank_bm25 is unavailable."""
        k1, b = 1.5, 0.75
        n_docs = len(self._doc_tokens)
        scores = np.zeros(n_docs, dtype=np.float32)
        if not query_tokens or n_docs == 0:
            return scores
        for i, doc_toks in enumerate(self._doc_tokens):
            if not doc_toks:
                continue
            tf_map = Counter(doc_toks)
            dl = len(doc_toks)
            denom_norm = k1 * (1.0 - b + b * (dl / self._avg_doc_len))
            s = 0.0
            for qt in query_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                s += idf * ((tf * (k1 + 1.0)) / (tf + denom_norm))
            scores[i] = s
        return scores

    def _try_load_sentence_transformer(self) -> bool:
        """Only load sentence-transformers if explicitly requested and cached locally."""
        if self.embedding_backend != "sentence_transformers":
            return False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            self._st_model = SentenceTransformer(model_name, local_files_only=True)
            texts = [c.embedding_text or c.content for c in self.chunks]
            emb = self._st_model.encode(texts, normalize_embeddings=True)
            self._dense_matrix = np.asarray(emb, dtype=np.float32)
            self._active_backend = "sentence-transformers-local"
            return True
        except Exception:
            self._st_model = None
            return False

    def _build_tfidf_vectors(self, stemmed_texts: List[str], raw_texts: List[str]) -> None:
        if TfidfVectorizer is None:
            # Pure NumPy TF-IDF fallback if scikit-learn is missing
            vocab = sorted(self._idf_map.keys())
            v_idx = {t: i for i, t in enumerate(vocab)}
            mat = np.zeros((len(self.chunks), max(len(vocab), 1)), dtype=np.float32)
            for r, toks in enumerate(self._doc_tokens):
                tf = Counter(toks)
                for term, count in tf.items():
                    c = v_idx.get(term)
                    if c is not None:
                        mat[r, c] = (1.0 + math.log(count)) * self._idf_map[term]
                norm = np.linalg.norm(mat[r])
                if norm > 0:
                    mat[r] /= norm
            self._dense_matrix = mat
            self._active_backend = "numpy-tfidf-fallback"
            return

        # Word n-grams on stemmed content + character n-grams on unstemmed content
        self._word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
            norm="l2",
            dtype=np.float32,
        )
        self._char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
            norm="l2",
            dtype=np.float32,
        )
        self._word_matrix = self._word_vectorizer.fit_transform(stemmed_texts)
        self._char_matrix = self._char_vectorizer.fit_transform(raw_texts)

        # Combine weighted L2-normalized dense embeddings into a single matrix
        w_dense = self._word_matrix.toarray().astype(np.float32) * math.sqrt(0.78)
        c_dense = self._char_matrix.toarray().astype(np.float32) * math.sqrt(0.22)
        combined = np.hstack([w_dense, c_dense])
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._dense_matrix = combined / norms

        if faiss is not None and self._dense_matrix.shape[0] > 0:
            # Build a real LangChain FAISS vectorstore (cosine/IP over L2-normalized vectors)
            self._lc_embeddings = _HybridTfidfEmbeddings(self._word_vectorizer, self._char_vectorizer)
            text_embeddings = list(
                zip(
                    [doc.page_content for doc in self._lc_documents],
                    self._dense_matrix.astype(np.float32).tolist(),
                )
            )
            metadatas = [doc.metadata for doc in self._lc_documents]
            self._lc_vectorstore = LangChainFAISS.from_embeddings(
                text_embeddings=text_embeddings,
                embedding=self._lc_embeddings,
                metadatas=metadatas,
                distance_strategy="MAX_INNER_PRODUCT",
            )
            self._faiss_index = self._lc_vectorstore.index
            self._active_backend = "langchain-faiss+bm25"
        else:
            self._active_backend = "langchain-tfidf+bm25"

    def _save_cache(self) -> None:
        paths = self._cache_paths()
        if not paths or self._dense_matrix is None:
            return
        npz_path, meta_path = paths
        try:
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz_path, dense_matrix=self._dense_matrix)
            meta = {
                "fingerprint": self._fingerprint,
                "backend": self._active_backend,
                "chunk_count": len(self.chunks),
                "dim": int(self._dense_matrix.shape[1]) if self._dense_matrix.ndim == 2 else 0,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            # Caching is an optimization; never fail indexing on disk write issues
            pass

    def build_index(self, force: bool = False) -> Dict[str, Any]:
        """Build (or rebuild) lexical BM25 and dense vector indices."""
        if self._indexed and not force:
            return self.backend_info()

        self._doc_tokens = []
        self._doc_raw_tokens = []
        self._doc_token_sets = []
        self._doc_raw_token_map = []
        self._faiss_index = None
        self._lc_documents = []
        self._lc_embeddings = None
        self._lc_vectorstore = None
        self._lc_bm25 = None
        self._word_vectorizer = None
        self._char_vectorizer = None
        self._word_matrix = None
        self._char_matrix = None
        self._dense_matrix = None

        if not self.chunks:
            self._indexed = True
            return self.backend_info()

        stemmed_texts, raw_texts = self._build_corpus_texts()
        self._compute_corpus_stats()
        self._lc_documents = [chunk_to_lc_document(ch) for ch in self.chunks]

        # 1. Lexical BM25 index via LangChain BM25Retriever (keeping exact French tokenizer)
        if BM25Okapi is not None:
            self._lc_bm25 = BM25Retriever.from_documents(
                self._lc_documents,
                preprocess_func=lambda t: tokenize_french(t, remove_stopwords=True, apply_stemming=True),
                k=len(self.chunks),
            )
            self._bm25 = self._lc_bm25.vectorizer
        else:
            self._bm25 = None

        # 2. Dense semantic vector index via LangChain FAISS
        used_st = self._try_load_sentence_transformer()
        if not used_st:
            self._build_tfidf_vectors(stemmed_texts, raw_texts)

        self._save_cache()
        self._indexed = True
        return self.backend_info()

    def as_langchain_retriever(
        self,
        top_k: int = 5,
        alpha: float = 0.55,
        diversify_docs: bool = True,
    ) -> LCBaseRetriever:
        """Return a LangChain BaseRetriever interface for use in LCEL chains."""
        if not self._indexed:
            self.build_index(force=False)
        return _LangChainHybridAdapter(
            hybrid=self,
            top_k=top_k,
            alpha=alpha,
            diversify_docs=diversify_docs,
        )

    def _encode_query_dense(self, query_stemmed: str, query_raw: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (combined_dense_scores, word_only_cosine_scores) in [0, 1]."""
        n_docs = len(self.chunks)
        if n_docs == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        if self._st_model is not None and self._dense_matrix is not None:
            q_emb = np.asarray(self._st_model.encode([query_raw], normalize_embeddings=True), dtype=np.float32)[0]
            sims = np.clip(self._dense_matrix @ q_emb, 0.0, 1.0)
            return sims, sims

        if self._word_vectorizer is not None and self._char_vectorizer is not None:
            qw = self._word_vectorizer.transform([query_stemmed])
            qc = self._char_vectorizer.transform([query_raw])
            word_sims = np.clip((self._word_matrix @ qw.T).toarray().ravel(), 0.0, 1.0)
            char_sims = np.clip((self._char_matrix @ qc.T).toarray().ravel(), 0.0, 1.0)
            combined = 0.78 * word_sims + 0.22 * char_sims
            return combined.astype(np.float32), word_sims.astype(np.float32)

        # Pure NumPy TF-IDF fallback
        if self._dense_matrix is not None:
            vocab = sorted(self._idf_map.keys())
            v_idx = {t: i for i, t in enumerate(vocab)}
            q_vec = np.zeros(self._dense_matrix.shape[1], dtype=np.float32)
            for term, count in Counter(query_stemmed.split()).items():
                c = v_idx.get(term)
                if c is not None:
                    q_vec[c] = (1.0 + math.log(count)) * self._idf_map[term]
            norm = np.linalg.norm(q_vec)
            if norm > 0:
                q_vec /= norm
            sims = np.clip(self._dense_matrix @ q_vec, 0.0, 1.0)
            return sims.astype(np.float32), sims.astype(np.float32)

        return np.zeros(n_docs, dtype=np.float32), np.zeros(n_docs, dtype=np.float32)

    def _compute_bm25_scores(self, query_tokens: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (raw_bm25_scores, calibrated_bm25_0_1) using absolute scaling."""
        n_docs = len(self.chunks)
        if not query_tokens or n_docs == 0:
            zeros = np.zeros(n_docs, dtype=np.float32)
            return zeros, zeros

        if self._bm25 is not None:
            raw = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
        else:
            raw = self._fallback_bm25_scores(query_tokens)
        raw = np.maximum(raw, 0.0)

        # Absolute calibration: depends on query IDF mass, NOT per-query max!
        # This ensures off-topic queries with 1 weak match do NOT scale up to 1.0.
        unique_q = list(dict.fromkeys(query_tokens))
        q_idf_sum = sum(self._idf_map.get(t, self._max_idf) for t in unique_q)
        scale = max(3.5, 0.95 * q_idf_sum)
        calibrated = 1.0 - np.exp(-raw / scale)
        return raw, np.clip(calibrated, 0.0, 1.0).astype(np.float32)

    def _compute_coverage_and_matches(
        self,
        doc_idx: int,
        original_stems: List[str],
        expanded_stems: List[str],
    ) -> Tuple[float, List[str], int]:
        """Compute IDF-weighted query coverage and readable matched terms."""
        doc_set = self._doc_token_sets[doc_idx]
        stem_to_raw = self._doc_raw_token_map[doc_idx]
        matched: List[str] = []
        seen_matched: Set[str] = set()

        total_idf = 0.0
        matched_idf = 0.0
        distinctive_hits = 0
        # Corpus-ubiquitous tokens (appearing in >65% of docs) carry lower specificity
        n_docs = max(len(self.chunks), 1)

        for st in dict.fromkeys(original_stems):
            idf = self._idf_map.get(st, self._max_idf)
            total_idf += idf
            if st in doc_set:
                matched_idf += idf
                if self._doc_freq.get(st, 0) / n_docs <= 0.60:
                    distinctive_hits += 1
                label = stem_to_raw.get(st, st)
                if label not in seen_matched:
                    matched.append(label)
                    seen_matched.add(label)

        # Count synonym hits with partial credit (0.8) so e.g. "livres" -> "document" works
        for st in dict.fromkeys(expanded_stems):
            if st in original_stems:
                continue
            if st in doc_set:
                idf = self._idf_map.get(st, self._max_idf)
                matched_idf += 0.65 * idf
                if self._doc_freq.get(st, 0) / n_docs <= 0.60:
                    distinctive_hits += 1
                label = stem_to_raw.get(st, st)
                if label not in seen_matched:
                    matched.append(label)
                    seen_matched.add(label)

        coverage = min(matched_idf / max(total_idf, 1e-6), 1.0)
        return float(coverage), matched, distinctive_hits

    @staticmethod
    def _is_generic_doc_token(token: str, doc_freq: Counter[str], n_docs: int) -> bool:
        if token in {"universit", "etudiant", "x", "usthb", "campus"}:
            return True
        return (doc_freq.get(token, 0) / max(n_docs, 1)) > 0.65

    def _calibrate_combined_score(
        self,
        dense_score: float,
        word_sim: float,
        bm25_cal: float,
        coverage: float,
        distinctive_hits: int,
        original_stems: List[str],
        alpha: float,
    ) -> float:
        """Calibrate final score into [0, 1] so off-topic queries score < 0.20."""
        base = alpha * dense_score + (1.0 - alpha) * bm25_cal

        # Count how many query terms are NOT generic boilerplate ("universite", "etudiant")
        n_docs = len(self.chunks)
        non_generic_q = [
            t for t in dict.fromkeys(original_stems)
            if not self._is_generic_doc_token(t, self._doc_freq, n_docs)
        ]

        # If query has specific words and NONE match lexically and word cosine is weak,
        # strongly dampen score so off-topic questions like "fusées étudiantes" stay < 0.20.
        if non_generic_q and distinctive_hits == 0:
            return float(np.clip(base * 0.28, 0.0, 0.16))

        # Smooth confidence boost/dampening using coverage and word similarity
        specificity_factor = 0.45 + 0.55 * min(coverage / 0.55, 1.0)
        score = base * specificity_factor

        # Extra boost when exact word-level similarity AND lexical BM25 both agree strongly
        if distinctive_hits >= 1 and word_sim >= 0.18 and bm25_cal >= 0.25:
            score = min(1.0, score * 1.18 + 0.06)

        return float(np.clip(score, 0.0, 1.0))

    def _select_with_diversity(
        self,
        ranked_indices: List[int],
        combined_scores: np.ndarray,
        top_k: int,
    ) -> List[int]:
        """Promote one strong chunk per distinct document into top_k while keeping sibling chunks from the top doc."""
        if top_k <= 1 or len(ranked_indices) <= 1:
            return ranked_indices[:top_k]

        top_idx = ranked_indices[0]
        top_doc = self.chunks[top_idx].document_id
        top_score = float(combined_scores[top_idx])
        # Raise the diversity threshold slightly so weak incidental matches (e.g. a date in
        # an unrelated section like DOC-008 Sport) do not crowd out sibling sections of top_doc.
        min_div_score = max(0.20, top_score * 0.55)

        selected: List[int] = [top_idx]
        seen_docs: Set[str] = {top_doc}
        deferred: List[int] = []

        # First pass: take best chunk from each distinct relevant document
        for idx in ranked_indices[1:]:
            doc_id = self.chunks[idx].document_id
            sc = float(combined_scores[idx])
            if doc_id not in seen_docs and sc >= min_div_score:
                selected.append(idx)
                seen_docs.add(doc_id)
                if len(selected) >= top_k:
                    return selected
            else:
                deferred.append(idx)

        # Second pass: prefer strong companion sections from the top document (e.g. DOC-002 Dérogation)
        top_doc_siblings = [
            idx for idx in deferred
            if self.chunks[idx].document_id == top_doc and float(combined_scores[idx]) >= 0.05
        ]
        other_deferred = [idx for idx in deferred if idx not in top_doc_siblings]

        for idx in (top_doc_siblings + other_deferred):
            selected.append(idx)
            if len(selected) >= top_k:
                break
        return selected

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.55,
        diversify_docs: bool = True,
    ) -> List[RetrievedChunk]:
        """Retrieve top_k chunks using hybrid Dense + BM25 + RRF scoring."""
        if not self._indexed:
            self.build_index(force=False)
        if not query or not query.strip() or not self.chunks:
            return []

        top_k = max(1, min(int(top_k), len(self.chunks)))
        alpha = float(np.clip(alpha, 0.0, 1.0))

        original_stems = tokenize_french(query, remove_stopwords=True, apply_stemming=True)
        raw_content = _tokenize_raw_content(query)
        if not original_stems:
            original_stems = tokenize_french(query, remove_stopwords=False, apply_stemming=True)
        if not raw_content:
            raw_content = tokenize_french(query, remove_stopwords=False, apply_stemming=False)

        expanded_stems = _expand_query_tokens(raw_content, original_stems)
        query_stemmed_str = " ".join(expanded_stems)
        query_raw_str = " ".join(raw_content)

        # 1. Dense cosine scores
        dense_scores, word_sims = self._encode_query_dense(query_stemmed_str, query_raw_str)
        # 2. Lexical BM25 scores (absolute calibration)
        raw_bm25, bm25_cal = self._compute_bm25_scores(expanded_stems)

        # 3. Reciprocal Rank Fusion (RRF) across dense and BM25 rankings
        n_docs = len(self.chunks)
        dense_order = np.argsort(-dense_scores)
        bm25_order = np.argsort(-raw_bm25)

        dense_ranks = np.empty(n_docs, dtype=np.int32)
        bm25_ranks = np.empty(n_docs, dtype=np.int32)
        for r, idx in enumerate(dense_order, start=1):
            dense_ranks[idx] = r
        for r, idx in enumerate(bm25_order, start=1):
            bm25_ranks[idx] = r

        rrf_scores = np.zeros(n_docs, dtype=np.float32)
        for i in range(n_docs):
            rrf_val = 0.0
            if dense_scores[i] > 0:
                rrf_val += alpha / (self.rrf_k + dense_ranks[i])
            if raw_bm25[i] > 0:
                rrf_val += (1.0 - alpha) / (self.rrf_k + bm25_ranks[i])
            rrf_scores[i] = rrf_val

        # 4. Calibrated combined score with query specificity gating
        combined_scores = np.zeros(n_docs, dtype=np.float32)
        matched_terms_map: List[List[str]] = [[] for _ in range(n_docs)]
        for i in range(n_docs):
            coverage, matched, distinctive_hits = self._compute_coverage_and_matches(
                i, original_stems, expanded_stems
            )
            matched_terms_map[i] = matched
            combined_scores[i] = self._calibrate_combined_score(
                dense_score=float(dense_scores[i]),
                word_sim=float(word_sims[i]),
                bm25_cal=float(bm25_cal[i]),
                coverage=coverage,
                distinctive_hits=distinctive_hits,
                original_stems=original_stems,
                alpha=alpha,
            )

        # Rank primarily by combined_score with rrf_score as tie-breaker
        ranked_indices = sorted(
            range(n_docs),
            key=lambda i: (float(combined_scores[i]), float(rrf_scores[i])),
            reverse=True,
        )

        if diversify_docs:
            selected_indices = self._select_with_diversity(ranked_indices, combined_scores, top_k)
        else:
            selected_indices = ranked_indices[:top_k]

        results: List[RetrievedChunk] = []
        for rank, idx in enumerate(selected_indices, start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    dense_score=round(float(dense_scores[idx]), 4),
                    bm25_score=round(float(bm25_cal[idx]), 4),
                    rrf_score=round(float(rrf_scores[idx]), 4),
                    combined_score=round(float(combined_scores[idx]), 4),
                    rank=rank,
                    matched_terms=matched_terms_map[idx],
                )
            )
        return results

    def backend_info(self) -> Dict[str, Any]:
        """Return diagnostic metadata about the active retrieval backend."""
        doc_ids = sorted({c.document_id for c in self.chunks})
        return {
            "backend": self._active_backend,
            "framework": "LangChain + FAISS + BM25Retriever",
            "requested_backend": self.embedding_backend,
            "chunk_count": len(self.chunks),
            "document_count": len(doc_ids),
            "has_bm25_lib": BM25Okapi is not None,
            "has_sklearn": TfidfVectorizer is not None,
            "has_faiss": faiss is not None,
            "has_lc_vectorstore": self._lc_vectorstore is not None,
            "vector_dim": int(self._dense_matrix.shape[1]) if self._dense_matrix is not None and self._dense_matrix.ndim == 2 else 0,
            "fingerprint": self._fingerprint,
            "cache_dir": str(self.index_dir) if self.index_dir else None,
        }
