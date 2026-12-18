"""Produce a reproducible synthetic cohort benchmark and safe JSON model."""

from pathlib import Path
import json
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

BASE = Path(__file__).parent / "web"
FEATURES = ["access", "screening", "serviceCost", "utilization"]


def train(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 101, (1200, 4))
    a, s, c, u = x.T
    # Deliberately fictional simulation, no patient records or clinical parameters.
    targets = [
        np.clip(
            25
            + 0.30 * a
            + 0.20 * s
            + 0.001 * a * s
            - 0.07 * u
            + rng.normal(0, 3, len(x)),
            0,
            100,
        ),
        3400 + 65 * c + 31 * u + 11 * s + 0.19 * c * u + rng.normal(0, 350, len(x)),
    ]
    train, test = train_test_split(np.arange(len(x)), test_size=0.25, random_state=seed)
    payload = dict(
        features=FEATURES, synthetic=True, train=len(train), test=len(test), models={}
    )
    for k, y in zip(("survival", "cost"), targets):
        rf = RandomForestRegressor(
            n_estimators=24, max_depth=5, min_samples_leaf=5, random_state=seed
        )
        rf.fit(x[train], y[train])
        estimate = rf.predict(x[test])
        forest = []
        for tree in rf.estimators_:
            t = tree.tree_
            forest.append(
                [
                    [
                        int(t.feature[i]),
                        float(t.threshold[i]),
                        int(t.children_left[i]),
                        int(t.children_right[i]),
                        round(float(t.value[i, 0, 0]), 6),
                    ]
                    for i in range(t.node_count)
                ]
            )
        payload["models"][k] = dict(
            trees=forest,
            mae=round(float(mean_absolute_error(y[test], estimate)), 2),
            r2=round(float(r2_score(y[test], estimate)), 3),
            importance=rf.feature_importances_.round(4).tolist(),
            pairs=np.column_stack([y[test], estimate]).round(2).tolist(),
        )
    (BASE / "model.json").write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf8"
    )
    return payload


if __name__ == "__main__":
    print({name: (m["mae"], m["r2"]) for name, m in train()["models"].items()})
