"""Unit tests. They need no models, index or LLM."""
from pathlib import Path

import pytest

from unirag import gate
from unirag.evaluate import is_correct
from unirag.generate import build_prompt, find_source
from unirag.ingest import chunk_pages, clean_pages, title_from
from unirag.retrieve import rrf, tokenize


def test_tokenize_keeps_polish_letters():
    assert tokenize("Opłata za Egzamin, §5") == ["opłata", "za", "egzamin", "5"]


def test_rrf_rewards_agreement():
    ranked = rrf([["a", "b", "c"], ["b", "d", "a"]])
    assert ranked[0][0] == "b"
    assert {doc for doc, _ in ranked} == {"a", "b", "c", "d"}


def test_chunks_respect_size_sections_and_pages():
    pages = [["§ 1", "one " * 30], ["more " * 30, "§ 2", "two " * 5]]
    chunks = chunk_pages(pages, max_words=25, overlap=5)
    assert all(len(c["text"].split()) <= 25 for c in chunks)
    assert chunks[0]["section"] == "§ 1" and chunks[0]["page"] == 1
    last = chunks[-1]
    assert last["section"] == "§ 2" and last["page"] == 2 and "more" not in last["text"]


def test_chunk_overlap_repeats_words():
    words = [f"w{i}" for i in range(30)]
    first, second = chunk_pages([[" ".join(words)]], max_words=20, overlap=5)
    assert first["text"].split()[-5:] == second["text"].split()[:5]


def test_clean_pages_removes_headers_and_page_numbers():
    pages = [["Vistula University", f"body {i}", str(i)] for i in range(1, 6)]
    assert clean_pages(pages) == [[f"body {i}"] for i in range(1, 6)]


def test_sections_include_chapter_title():
    pages = [["Chapter II", "Diploma seminar", "§2", "The seminar lasts two semesters."]]
    assert chunk_pages(pages, 50, 10)[0]["section"] == "Chapter II Diploma seminar, §2"


def test_clean_pages_drops_table_of_contents():
    assert clean_pages([["Chapter I General .......... 3", "Real text"]]) == [["Real text"]]


def test_gate():
    assert gate.passes([{"score": 2.0}], threshold=1.0)
    assert not gate.passes([{"score": 0.5}], threshold=1.0)
    assert not gate.passes([], threshold=-100)


def test_tune_threshold_separates_scores():
    threshold, accuracy = gate.tune_threshold([3.0, 4.0, 5.0], [-2.0, 0.0])
    assert 0.0 < threshold < 3.0 and accuracy == 1.0
    with pytest.raises(ValueError):
        gate.tune_threshold([], [1.0])


def test_find_source_prefers_matching_numbers():
    hits = [{"text": "Results are announced within 7 days."}, {"text": "Apply within 5 days of the results."}]
    assert find_source("You have 5 days to apply.", hits) == 1
    assert find_source("Parking is free on Sundays.", hits) is None


def test_prompt_contains_source_and_question():
    hit = {"title": "Rules", "page": 14, "page_end": 14, "section": "§ 3", "text": "Two retakes."}
    prompt = build_prompt("How many retakes?", [hit])
    assert "[1] Rules, page 14" in prompt and "How many retakes?" in prompt


def test_title_from_filename():
    assert title_from(Path("study_regulations_2025_en.pdf")) == "Study regulations 2025 (EN)"


def test_is_correct_checks_file_page_and_text():
    row = {"gold": [("a.pdf", 5)], "must_contain": ""}
    hit = {"source": "a.pdf", "page": 4, "page_end": 5, "text": "PLN 450"}
    assert is_correct(hit, row)
    assert not is_correct({**hit, "source": "b.pdf"}, row)
    assert not is_correct({**hit, "page_end": 4}, row)
    assert not is_correct(hit, {**row, "must_contain": "PLN 999"})
