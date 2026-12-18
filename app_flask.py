"""Fictional cohort simulation. No individual health data or clinical use."""

import json
from pathlib import Path
from flask import Flask, request, jsonify

WEB = Path(__file__).parent / "web"
app = Flask(__name__, static_folder=str(WEB), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 4096
DATA = json.loads((WEB / "model.json").read_text())


def predict(features):
    if not isinstance(features, dict) or set(features) != set(DATA["features"]):
        raise ValueError("Provide exactly the four cohort indices.")
    vector = [features[k] for k in DATA["features"]]
    if any(type(v) not in (int, float) or not 0 <= v <= 100 for v in vector):
        raise ValueError("Each value must be a number from 0 to 100.")

    def walk(tree):
        node = tree[0]
        while node[0] >= 0:
            feature, threshold, left, right, _ = node
            node = tree[left if vector[feature] <= threshold else right]
        return node[4]

    return {
        key: round(sum(map(walk, m["trees"])) / len(m["trees"]), 3)
        for key, m in DATA["models"].items()
    }


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/predict")
def api():
    try:
        return jsonify(synthetic=True, outputs=predict(request.get_json(silent=True)))
    except ValueError as ex:
        return jsonify(error=str(ex)), 400


@app.get("/health")
def health():
    return jsonify(ready=True, synthetic=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8093)
