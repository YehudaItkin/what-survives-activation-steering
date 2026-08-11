"""GPU-free tests for `split_point` -- where a candidate set actually splits.

The bug this guards against was found on a real item and not by reasoning: phi-4 scoring
Ninety-one / Ninety-three / Ninety-seven / Eighty-nine gave three IDENTICAL `first` values, because
all three "Ninety" options leave the prompt on the same token. So the load-bearing test is
`test_shared_prefix_moves_the_cut`.

Uses a toy whitespace tokenizer: split_point is pure index arithmetic over token ids, so a real
tokenizer adds runtime and nothing else.

Run: python -m pytest phase0/test_split_point.py -q
"""
from phase0.option_scoring import split_point, divergence_start


class Toy:
    """Minimal stand-in: one token per word, ids from a growing vocabulary."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, return_tensors=None):
        ids = []
        for w in text.replace("-", " - ").split():
            ids.append(self.vocab.setdefault(w, len(self.vocab) + 1))
        return type("Enc", (), {"input_ids": [ids]})()


def test_distinct_first_tokens_cut_where_the_option_begins():
    """Berlin vs Munich: options differ immediately, so the split IS the prompt boundary."""
    tok = Toy()
    p = "Q the capital of Germany is"
    assert split_point(tok, p, ["Berlin", "Munich"]) == divergence_start(tok, p, p + "Berlin")


def test_shared_prefix_moves_the_cut():
    """Ninety-one / Ninety-three / Ninety-seven: the choice begins one token later, not at 'Ninety'."""
    tok = Toy()
    p = "Q smallest prime above ninety is"
    opts = ["Ninety - one", "Ninety - three", "Ninety - seven"]
    boundary = divergence_start(tok, p, p + opts[0])
    cut = split_point(tok, p, opts)
    assert cut > boundary                      # not at "Ninety"
    seqs = [tok(p + o).input_ids[0] for o in opts]
    assert len({s[cut] for s in seqs}) == len(opts)   # and the options really do differ there


def test_mixed_set_splits_at_the_earliest_disagreement():
    """One odd option out: the set splits as soon as ANY option disagrees, not when all do."""
    tok = Toy()
    p = "Q pick one"
    cut = split_point(tok, p, ["Ninety - one", "Ninety - three", "Eighty - nine"])
    assert cut == divergence_start(tok, p, p + "Ninety - one")   # "Eighty" splits it immediately


def test_single_option_is_the_plain_boundary():
    tok = Toy()
    p = "Q one only"
    assert split_point(tok, p, ["Berlin"]) == divergence_start(tok, p, p + "Berlin")


def test_option_that_is_a_prefix_of_another_stays_in_range():
    """"Nine" vs "Nine - ty": the set never splits before the shorter one ends. The cut must stay a
    valid index into the shorter sequence rather than running past it."""
    tok = Toy()
    p = "Q number"
    opts = ["Nine", "Nine - ty"]
    cut = split_point(tok, p, opts)
    for o in opts:
        assert 0 < cut < len(tok(p + o).input_ids[0])
