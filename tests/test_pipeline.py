import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentinelguard.data_gen import generate
from sentinelguard.train import best_threshold
import numpy as np


def test_generate_is_imbalanced():
    df = generate(5000)
    assert 0.002 < df.is_fraud.mean() < 0.03


def test_threshold_in_range():
    y = np.array([0] * 90 + [1] * 10)
    p = np.r_[np.linspace(0, .6, 90), np.linspace(.4, 1, 10)]
    t, _ = best_threshold(y, p)
    assert 0 <= t <= 1
