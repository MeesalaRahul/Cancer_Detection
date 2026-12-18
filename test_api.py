import unittest
from app_flask import app, DATA, predict


class Tests(unittest.TestCase):
    def test_success(self):
        client = app.test_client()
        res = client.get("/")
        self.assertEqual(res.status_code, 200)
        res.close()
        row = {k: 50 for k in DATA["features"]}
        answer = client.post("/predict", json=row).get_json()
        self.assertTrue(answer["synthetic"])
        self.assertEqual(answer["outputs"], predict(row))
        self.assertLess(
            predict(row)["cost"], predict(dict(row, serviceCost=99))["cost"]
        )
        for sample in (
            None,
            {},
            dict(row, access=-1),
            dict(row, access=True),
            dict(row, age=15),
        ):
            self.assertEqual(client.post("/predict", json=sample).status_code, 400)
        for model in DATA["models"].values():
            self.assertEqual(len(model["pairs"]), DATA["test"])
            self.assertEqual(len(model["trees"]), 24)
