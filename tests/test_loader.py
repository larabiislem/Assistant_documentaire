"""Tests unitaires pour src/loader.py (métadonnées, découpage, questions de test)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Set

import pytest

from src.config import BASE_DIR, DEFAULT_MAX_CHUNK_CHARS, DEFAULT_MIN_CHUNK_CHARS
from src.loader import (
    Chunk,
    DocumentMeta,
    TestQuestion,
    load_corpus,
    load_metadata,
    load_test_questions,
)

CORPUS_DIR: Path = BASE_DIR / "corpus (1)"


class TestLoadMetadata:
    """Vérifie le chargement de metadata.csv et des fichiers Markdown."""

    def test_loads_all_ten_documents(self) -> None:
        metas = load_metadata(CORPUS_DIR)
        assert len(metas) == 10
        assert all(isinstance(m, DocumentMeta) for m in metas)

        ids = {m.document_id for m in metas}
        expected_ids: Set[str] = {f"DOC-{i:03d}" for i in range(1, 11)}
        assert ids == expected_ids

    def test_metadata_fields_complete_and_files_exist(self) -> None:
        metas = load_metadata(CORPUS_DIR)
        for meta in metas:
            assert meta.titre
            assert meta.type in {"règlement", "procédure", "information", "note de service"}
            assert meta.date_publication.startswith("2026-")
            assert meta.version
            assert meta.source_url.startswith("https://")
            assert meta.fichier.endswith(".md")
            assert Path(meta.filepath).exists(), f"Fichier absent : {meta.filepath}"
            assert meta.char_count > 0
            assert meta.section_count >= 1
            assert meta.raw_content.strip() != ""


class TestLoadCorpus:
    """Vérifie le découpage orienté sections et la conservation des métadonnées."""

    def test_chunks_preserve_all_documents_and_metadata(self) -> None:
        metas, chunks = load_corpus(
            CORPUS_DIR,
            max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS,
            min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
        )
        assert len(metas) == 10
        assert len(chunks) >= 10
        assert all(isinstance(c, Chunk) for c in chunks)

        meta_by_id: Dict[str, DocumentMeta] = {m.document_id: m for m in metas}
        chunk_doc_ids: Set[str] = {c.document_id for c in chunks}
        assert chunk_doc_ids == set(meta_by_id.keys())

        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Les chunk_id doivent être uniques"

        for chunk in chunks:
            meta = meta_by_id[chunk.document_id]
            assert chunk.titre == meta.titre
            assert chunk.type == meta.type
            assert chunk.date_publication == meta.date_publication
            assert chunk.version == meta.version
            assert chunk.source_url == meta.source_url
            assert chunk.fichier == meta.fichier
            assert chunk.section.strip() != ""
            assert chunk.content.strip() != ""
            assert chunk.embedding_text.strip() != ""
            assert chunk.char_count == len(chunk.content)
            assert chunk.char_count > 0

    def test_chunk_bounds_and_section_titles(self) -> None:
        _, chunks = load_corpus(
            CORPUS_DIR,
            max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS,
            min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
        )
        for chunk in chunks:
            assert chunk.char_count <= DEFAULT_MAX_CHUNK_CHARS, (
                f"Chunk trop long ({chunk.char_count}) : {chunk.chunk_id}"
            )
            assert "\r" not in chunk.content, "CRLF résiduel dans le contenu du chunk"
            assert not chunk.content.startswith("\ufeff"), "BOM UTF-8 résiduel"
            assert chunk.document_id in chunk.chunk_id

        # Vérifie la présence de sections clés attendues (notamment Q08)
        doc007_sections = {c.section.lower() for c in chunks if c.document_id == "DOC-007"}
        assert any("horaires" in s for s in doc007_sections)
        assert any("emprunt" in s for s in doc007_sections)

        doc010_sections = {c.section.lower() for c in chunks if c.document_id == "DOC-010"}
        assert any("modification" in s or "horaires" in s for s in doc010_sections)


class TestLoadTestQuestions:
    """Vérifie le parsing robuste de questions_test.csv malgré le formatage cassé."""

    def test_parses_all_fifteen_questions(self) -> None:
        questions = load_test_questions(CORPUS_DIR)
        assert len(questions) == 15
        assert all(isinstance(q, TestQuestion) for q in questions)

        q_ids = [q.question_id for q in questions]
        assert q_ids == [f"Q{i:02d}" for i in range(1, 16)]

    def test_exact_types_and_sources_for_critical_questions(self) -> None:
        qmap: Dict[str, TestQuestion] = {
            q.question_id: q for q in load_test_questions(CORPUS_DIR)
        }

        expected = {
            "Q01": ("DOC-002", "standard"),
            "Q04": ("DOC-004", "standard"),
            "Q06": ("DOC-005", "standard"),
            "Q08": ("DOC-010", "multi-documents"),
            "Q09": ("DOC-004", "standard"),
            "Q10": ("DOC-007", "standard"),
            "Q14": ("", "hors_sujet"),
            "Q15": ("DOC-004", "standard"),
        }

        for qid, (src, qtype) in expected.items():
            q = qmap[qid]
            assert q.source_attendue == src, f"{qid}: source={q.source_attendue!r} != {src!r}"
            assert q.type == qtype, f"{qid}: type={q.type!r} != {qtype!r}"
            assert q.question.strip().endswith("?"), f"{qid}: question mal parsée: {q.question!r}"
            assert q.reponse_attendue.strip() != "", f"{qid}: réponse attendue vide"
            assert not q.type.endswith(";"), f"{qid}: point-virgule résiduel dans type"
            assert '""' not in q.question and '""' not in q.reponse_attendue

    def test_q06_without_trailing_semicolon_is_clean(self) -> None:
        qmap = {q.question_id: q for q in load_test_questions(CORPUS_DIR)}
        q06 = qmap["Q06"]
        assert "compte étudiant" in q06.question.lower()
        assert "48 heures" in q06.reponse_attendue.lower()
        assert q06.source_attendue == "DOC-005"
        assert q06.type == "standard"

    def test_q14_off_topic_refusal_sentence(self) -> None:
        qmap = {q.question_id: q for q in load_test_questions(CORPUS_DIR)}
        q14 = qmap["Q14"]
        assert "fusées" in q14.question.lower()
        assert "non disponible" in q14.reponse_attendue.lower()
        assert q14.source_attendue == ""
        assert q14.type == "hors_sujet"
