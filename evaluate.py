"""Run the real RAG pipeline against independently checked PDF expectations."""
from unittest.mock import patch

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from main import PDF, QUESTIONS, answer, setup

# Test expectations only. The answer pipeline never reads these values.
ESOP = ["1-year", "25%", "4 years", "75%", "equal quarterly", "12 quarters"]
HOTEL = ["$350 USD per night", "excluding local occupancy taxes", "prior VP Finance approval"]
LEAVE = ["6 weeks", "30 working days", "100% paid", "6 months", "26 weeks"]
EXPECTED = [{11: ESOP}, {}, {27: HOTEL}, {39: LEAVE}, {}]
EXTRA = [
    ("Who is the chief executive of NovaPay?", {}),
    ("What is the ESOP vesting schedule for Band-3 engineers and what is the cafeteria menu?", {}),
    ("What is the ESOP vesting schedule for Band-3 engineers and how many weeks of paid "
     "paternity leave do full-time employees receive?", {11: ESOP, 39: LEAVE}),
]


def matches(result, expected, pages):
    if not expected:
        return result == {"answer": "[not found]", "sources": []}
    if result["sources"] != list(expected):
        return False
    text = result["answer"]
    # Verify each policy's facts and the exact extracted passage on its page.
    for page, facts in expected.items():
        if not all(fact in text and fact in pages[page] for fact in facts):
            return False
    if len(expected) == 1:
        return text in pages[next(iter(expected))]
    # The two-page test joins the two quotes with one space.
    first, second = expected
    return any(text[:i] in pages[first] and text[i+1:] in pages[second]
               for i, char in enumerate(text) if char == " ")


def main():
    _, db = setup()
    count = db.count()
    pages = {i: " ".join(page.extract_text().split())
             for i, page in enumerate(PdfReader(PDF).pages, 1)}
    tests = list(zip(QUESTIONS, EXPECTED)) + EXTRA
    passed = 0
    for i, (question, expected) in enumerate(tests, 1):
        result = answer(question)
        ok = matches(result, expected, pages)
        passed += int(ok)
        label = f"Q{i}" if i <= len(QUESTIONS) else f"Extra {i-len(QUESTIONS)}"
        print(f"{label}: {'PASS' if ok else 'FAIL'}  expected {list(expected)}  "
              f"actual {result['sources']}", flush=True)
        if not ok:
            print(question, result)
    # Force a fresh setup. Fail if it attempts to encode any documents.
    setup.cache_clear()
    with patch.object(SentenceTransformer, "encode", side_effect=AssertionError("Unexpected embedding")):
        _, reopened = setup()
    reloaded = count > 0 and reopened.count() == count and reopened.name == db.name
    print(f"Persistence: {'PASS' if reloaded else 'FAIL'} ({count} chunks)")
    print(f"{passed}/{len(tests)} question checks passed")
    return 0 if reloaded and passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
