from graph.selection import RoundSnapshot, select_best_snapshot


def snap(r, c=0, u=0, uc=0, score=3.75):
    return RoundSnapshot(round=r, draft=f"d{r}", contradicted_count=c,
                         unsupported_count=u, uncited_count=uc, editor_score=score)


def test_regressed_round_loses():
    assert select_best_snapshot([snap(1, u=2), snap(2, u=3)]).round == 1


def test_contradicted_dominates():
    assert select_best_snapshot([snap(1, c=1, u=0), snap(2, c=0, u=5)]).round == 2


def test_tie_prefers_earliest():
    assert select_best_snapshot([snap(1), snap(2), snap(3)]).round == 1


def test_missing_scores_do_not_crash():
    assert select_best_snapshot([snap(1, score=None), snap(2, score=None)]).round == 1


def test_empty_returns_none():
    assert select_best_snapshot([]) is None