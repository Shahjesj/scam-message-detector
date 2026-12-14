from scam_detector.data import (
    LEGIT,
    SCAM,
    build_dataset,
    dataset_summary,
    generate_synthetic_india,
    load_uci,
    normalize,
)


def test_uci_loads_with_both_labels():
    examples = load_uci()
    assert len(examples) > 5000
    labels = {e.label for e in examples}
    assert labels == {LEGIT, SCAM}
    assert all(e.source == "uci" for e in examples)
    # Spam is the minority in the real collection.
    assert sum(e.label for e in examples) < len(examples) / 2


def test_synthetic_india_balanced_and_labelled():
    examples = generate_synthetic_india(n_per_class=100, seed=7)
    assert len(examples) == 200
    assert sum(e.label for e in examples) == 100
    assert all(e.source == "synthetic-india" for e in examples)
    # No duplicate synthetic texts.
    assert len({e.text.lower() for e in examples}) == 200


def test_synthetic_is_deterministic_per_seed():
    a = generate_synthetic_india(n_per_class=20, seed=3)
    b = generate_synthetic_india(n_per_class=20, seed=3)
    assert [e.text for e in a] == [e.text for e in b]


def test_splits_stratified_and_no_leakage():
    splits = build_dataset(seed=42)
    summary = dataset_summary(splits)
    total = sum(s["total"] for s in summary.values())
    assert total > 6000
    for split in splits.values():
        assert any(e.label == SCAM for e in split)
        assert any(e.label == LEGIT for e in split)
    # No identical message in two splits.
    seen = {}
    for name, split in splits.items():
        for e in split:
            key = e.text.lower()
            assert key not in seen, f"leakage: {key!r} in {seen.get(key)} and {name}"
            seen[key] = name
    # Roughly 70/15/15.
    assert 0.65 < summary["train"]["total"] / total < 0.75


def test_normalize_collapses_whitespace():
    assert normalize("  hello \n\t world  ") == "hello world"
