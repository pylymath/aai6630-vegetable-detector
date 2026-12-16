import math

from train import select_lr

SWEEP = [{"lr": 0.003, "val_AP50": 0.57, "dev_survival": 0.91},
         {"lr": 0.01, "val_AP50": 0.61, "dev_survival": 0.85},
         {"lr": 0.03, "val_AP50": 0.63, "dev_survival": 0.69},
         {"lr": 0.1, "val_AP50": math.nan, "dev_survival": 0.2}]


def test_val_ap_rule():
    assert select_lr(SWEEP, "val_ap", 0.6)[0] == 0.03


def test_constrained_rule_respects_floor():
    lr, info = select_lr(SWEEP, "constrained", 0.8)
    assert lr == 0.01 and info["eligible_lrs"] == [0.003, 0.01] and not info["fallback"]


def test_constrained_fallback_picks_highest_survival():
    lr, info = select_lr(SWEEP, "constrained", 0.95)
    assert lr == 0.003 and info["fallback"]
