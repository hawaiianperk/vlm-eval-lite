from vlm_eval_lite.metrics import exact_match, token_f1


def test_exact_match() -> None:
    assert exact_match("Green", "green") == 1.0


def test_token_f1() -> None:
    score = token_f1("no pleural effusion", "pleural effusion")
    assert score > 0.6
