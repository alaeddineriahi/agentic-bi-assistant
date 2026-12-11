import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from run_eval import matches  # noqa: E402


def test_matcher():
    gold = [["Enterprise", 15565223.43], ["SME", 48635736.35]]
    assert matches(gold, [["Enterprise", 15565223.43], ["SME", 48635736.35]])
    assert matches(gold, [["SME", 48635736.35, 0.76], ["Enterprise", 15565223.4, 0.24]])  # other order, extra column
    assert not matches(gold, [["Enterprise", 15565223.43]])                              # missing row
    assert not matches(gold, [["Enterprise", 1.0], ["SME", 48635736.35]])                 # wrong value
    assert matches([[27.61]], [["Security", 27.61]])
