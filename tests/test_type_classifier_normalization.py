import sys
import types


# Provide a lightweight inflect stub for tests (others may override as needed)
mod = types.ModuleType("inflect")

class _Engine:
    def singular_noun(self, word):
        w = str(word).lower()
        if w == "books":
            return "book"
        if w == "authors":
            return "author"
        if w == "series":
            return False
        return None

mod.engine = lambda: _Engine()
sys.modules["inflect"] = mod

from tot.planner.type_classifier import _normalize_for_keys

def test_preserve_apostrophe_tokens():
    assert _normalize_for_keys("L’uomo scomparso") == "l'uomo scomparso"
    assert _normalize_for_keys("O’Connor") == "o'connor"
    assert _normalize_for_keys("rock’n’roll") == "rock'n'roll"

def test_english_singular_only():
    assert _normalize_for_keys("Books") == "book"
    assert _normalize_for_keys("authors") == "author"
    assert _normalize_for_keys("series") == "series"
