"""Chargement du corpus Markdown, des métadonnées et des questions de test."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MIN_CHUNK_CHARS,
    get_settings,
)

_H2_PATTERN = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_WHOLE_LINE_QUOTED_PATTERN = re.compile(r'^"(Q\d+,.*)"$')


class DocumentMeta(BaseModel):
    """Métadonnées et contenu brut d'un document officiel du corpus."""

    document_id: str
    titre: str
    type: str
    date_publication: str
    version: str
    source_url: str
    fichier: str
    filepath: Path
    char_count: int = 0
    section_count: int = 0
    raw_content: str = ""


class Chunk(BaseModel):
    """Segment sémantique issu d'une section Markdown d'un document."""

    chunk_id: str
    document_id: str
    titre: str
    type: str
    date_publication: str
    version: str
    source_url: str
    fichier: str
    section: str
    content: str
    embedding_text: str
    char_count: int
    chunk_index: int


class TestQuestion(BaseModel):
    """Question d'évaluation issue de questions_test.csv."""

    question_id: str
    question: str
    reponse_attendue: str
    source_attendue: str
    type: str


def _resolve_corpus_dir(corpus_dir: Optional[Path]) -> Path:
    if corpus_dir is not None:
        return Path(corpus_dir)
    return get_settings().corpus_dir


def read_text_auto(path: Path) -> str:
    """Lit un fichier texte en détectant UTF-32, UTF-16 (LE/BE), UTF-8-SIG, UTF-8 ou Latin-1."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        text = raw.decode("utf-32")
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if b"\x00" in raw[:200]:
                text = raw.decode("utf-16-le", errors="replace")
            else:
                text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_sections(markdown_text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Découpe un document Markdown sur les titres ## en conservant le préambule."""
    text = markdown_text.strip()
    matches = list(_H2_PATTERN.finditer(text))
    if not matches:
        return "", [("Général", text)] if text else []

    preamble = text[: matches[0].start()].strip()
    sections: List[Tuple[str, str]] = []
    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return preamble, sections


def _extract_version_line(preamble: str, doc: DocumentMeta) -> str:
    """Retourne la ligne de version/date du document si présente, sinon la reconstruit."""
    for line in preamble.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if "version" in cleaned.lower() or "202" in cleaned:
            return cleaned
    return f"Version {doc.version} — {doc.date_publication}"


def _split_long_text(
    text: str,
    max_chunk_chars: int,
    overlap: int,
) -> List[str]:
    """Découpe un texte > max_chunk_chars par fenêtre glissante respectant les frontières."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(cleaned) <= max_chunk_chars:
        return [cleaned] if cleaned else []

    safe_overlap = max(0, min(overlap, max_chunk_chars // 2))
    chunks: List[str] = []
    start = 0
    total = len(cleaned)

    while start < total:
        end = min(total, start + max_chunk_chars)
        if end < total:
            # Cherche une frontière naturelle dans la seconde moitié de la fenêtre.
            min_cut = start + max(1, max_chunk_chars // 2)
            window = cleaned[min_cut:end]
            cut_rel = -1
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    cut_rel = pos + len(sep)
                    break
            if cut_rel > 0:
                end = min_cut + cut_rel

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break

        next_start = max(start + 1, end - safe_overlap)
        # Aligne le début du chevauchement sur le début d'un mot.
        if next_start > start and next_start < total and not cleaned[next_start - 1].isspace():
            ws = cleaned.find(" ", next_start, end)
            if ws != -1 and ws + 1 < end:
                next_start = ws + 1
        start = next_start

    return chunks


def _build_embedding_text(
    doc: DocumentMeta,
    section: str,
    content: str,
    version_line: str,
) -> str:
    """Construit le texte enrichi (titre + section + version/type + contenu) pour l'indexation."""
    return (
        f"{doc.titre} — {section}\n"
        f"[{doc.document_id} | {doc.type} | {version_line} | {doc.date_publication}]\n"
        f"{content}"
    )


def load_metadata(corpus_dir: Optional[Path] = None) -> List[DocumentMeta]:
    """Charge metadata.csv et hydrate les informations de base de chaque document."""
    base_dir = _resolve_corpus_dir(corpus_dir)
    meta_path = base_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Fichier metadata.csv introuvable : {meta_path}")

    raw_csv = read_text_auto(meta_path)
    reader = csv.DictReader(io.StringIO(raw_csv))

    documents: List[DocumentMeta] = []
    for row in reader:
        doc_id = (row.get("document_id") or "").strip()
        if not doc_id:
            continue
        fichier = (row.get("fichier") or "").strip()
        filepath = base_dir / fichier
        raw_content = read_text_auto(filepath).strip() if filepath.exists() else ""
        _, sections = _extract_sections(raw_content) if raw_content else ("", [])

        documents.append(
            DocumentMeta(
                document_id=doc_id,
                titre=(row.get("titre") or "").strip(),
                type=(row.get("type") or "").strip(),
                date_publication=(row.get("date_publication") or "").strip(),
                version=(row.get("version") or "").strip(),
                source_url=(row.get("source_url") or "").strip(),
                fichier=fichier,
                filepath=filepath,
                char_count=len(raw_content),
                section_count=len(sections),
                raw_content=raw_content,
            )
        )
    return documents


def load_corpus(
    corpus_dir: Optional[Path] = None,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Tuple[List[DocumentMeta], List[Chunk]]:
    """Charge les documents du corpus et les découpe en chunks par section Markdown."""
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars doit être strictement positif.")
    _ = min_chunk_chars  # Conservé pour compatibilité API ; les sections courtes officielles restent intactes.

    documents = load_metadata(corpus_dir)
    chunks: List[Chunk] = []

    for doc in documents:
        if not doc.raw_content:
            continue
        preamble, sections = _extract_sections(doc.raw_content)
        version_line = _extract_version_line(preamble, doc)
        doc.section_count = len(sections)

        for sec_idx, (section_title, section_body) in enumerate(sections, start=1):
            pieces = _split_long_text(
                section_body,
                max_chunk_chars=max_chunk_chars,
                overlap=overlap,
            )
            for sub_idx, piece in enumerate(pieces):
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue
                chunk_id = f"{doc.document_id}::sec-{sec_idx:02d}::c{sub_idx}"
                embedding_text = _build_embedding_text(
                    doc=doc,
                    section=section_title,
                    content=cleaned_piece,
                    version_line=version_line,
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=doc.document_id,
                        titre=doc.titre,
                        type=doc.type,
                        date_publication=doc.date_publication,
                        version=doc.version,
                        source_url=doc.source_url,
                        fichier=doc.fichier,
                        section=section_title,
                        content=cleaned_piece,
                        embedding_text=embedding_text,
                        char_count=len(cleaned_piece),
                        chunk_index=len(chunks),
                    )
                )

    return documents, chunks


def _normalize_question_csv_line(raw_line: str) -> str:
    """Nettoie une ligne malformée de questions_test.csv (point-virgule final, guillemets globaux)."""
    line = raw_line.strip()
    if line.endswith(";"):
        line = line[:-1].rstrip()

    match = _WHOLE_LINE_QUOTED_PATTERN.match(line)
    if match:
        inner = match.group(1)
        # Remplace les guillemets doublés d'échappement CSV imbriqué.
        line = inner.replace('""', '"')
    return line


def _parse_question_fields(line: str) -> List[str]:
    """Parse une ligne CSV normalisée en exactement 5 colonnes."""
    parsed = next(csv.reader([line], delimiter=",", quotechar='"'))
    if len(parsed) == 5:
        return [col.strip() for col in parsed]

    # Filet de sécurité si une virgule non échappée apparaît dans la réponse ou la question.
    if len(parsed) > 5:
        question_id = parsed[0].strip()
        q_type = parsed[-1].strip()
        source_attendue = parsed[-2].strip()
        question = parsed[1].strip()
        reponse_attendue = ",".join(col.strip() for col in parsed[2:-2]).strip()
        return [question_id, question, reponse_attendue, source_attendue, q_type]

    raise ValueError(f"Ligne de question invalide ({len(parsed)} colonnes) : {line!r}")


def load_test_questions(corpus_dir: Optional[Path] = None) -> List[TestQuestion]:
    """Charge et nettoie les 15 questions d'évaluation de questions_test.csv."""
    base_dir = _resolve_corpus_dir(corpus_dir)
    csv_path = base_dir / "questions_test.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier questions_test.csv introuvable : {csv_path}")

    raw_text = read_text_auto(csv_path)
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return []

    questions: List[TestQuestion] = []
    for idx, raw_line in enumerate(lines):
        normalized = _normalize_question_csv_line(raw_line)
        if idx == 0 and normalized.lower().startswith("question_id"):
            continue
        fields = _parse_question_fields(normalized)
        questions.append(
            TestQuestion(
                question_id=fields[0],
                question=fields[1],
                reponse_attendue=fields[2],
                source_attendue=fields[3],
                type=fields[4],
            )
        )
    return questions
