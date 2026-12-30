from pathlib import Path
from unittest import mock

import pytest

from app.medswin import topical


@pytest.fixture
def system_dictionary_absent():
    """Pretend the macOS word list is not on this machine (as in the python:3.12-slim image)."""
    real_exists = Path.exists

    def fake_exists(self):
        if str(self) == "/usr/share/dict/words":
            return False
        return real_exists(self)

    topical._english_words.cache_clear()
    with mock.patch.object(Path, "exists", fake_exists):
        yield
    topical._english_words.cache_clear()


def test_scope_and_required_names_do_not_depend_on_the_system_dictionary(system_dictionary_absent):
    assert topical.question_in_scope("What is the capital of Australia?") is False
    assert topical._must_appear("stroke") is False


def test_a_missing_bundled_word_list_raises_instead_of_returning_an_empty_set(tmp_path, monkeypatch):
    monkeypatch.setattr(topical, "_WORD_LIST_PATH", tmp_path / "absent.txt.gz")
    topical._english_words.cache_clear()
    try:
        with pytest.raises(FileNotFoundError):
            topical._english_words()
    finally:
        topical._english_words.cache_clear()


def test_the_bundled_word_list_is_the_resource_file_under_app_resources():
    expected = Path(topical.__file__).resolve().parents[1] / "resources" / "english_words.txt.gz"
    assert topical._WORD_LIST_PATH == expected
    assert expected.is_file()
