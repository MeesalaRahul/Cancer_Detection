"""Run with python check_csv.py in the optional training environment."""

import csv
import io
import unittest

from evaluate_csv import CATEGORIES, NUMERIC, OUTCOMES, REQUIRED, evaluate, read_cases


def example(age=None):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=[*REQUIRED, "Ignored_Field"])
    writer.writeheader()
    for i in range(80):
        row = {key: "A" if i % 2 else "B" for key in CATEGORIES}
        row.update(
            Age=age if age is not None else 25 + i % 40,
            Incidence_Rate=i / 2,
            Mortality_Rate=10 + i % 5,
            Cost_of_Treatment=1000 + 10 * i,
            Survival_Rate=20 + 0.5 * i,
            Prediction="Yes",
            Ignored_Field="unused",
        )
        writer.writerow(row)
    writer.writerow({"Prediction": "No"})
    stream.seek(0)
    return stream


class CsvChecks(unittest.TestCase):
    def test_outcomes_and_other_fields_cannot_enter_inputs(self):
        inputs, targets = read_cases(example())
        self.assertEqual(len(inputs), 80)
        self.assertEqual(set(inputs[0]), set(NUMERIC + CATEGORIES))
        self.assertEqual(set(targets[0]), set(OUTCOMES))
        metrics = evaluate(example())
        self.assertEqual(metrics["test_rows"], 20)
        for key in OUTCOMES:
            result = metrics["outcomes"][key]
            self.assertLess(result["mae"], result["median_baseline_mae"])

    def test_reject_bad_schema_and_nonfinite_values(self):
        for sample in (io.StringIO("Prediction,Age"), example("NaN"), example(-1)):
            with self.assertRaises(ValueError):
                read_cases(sample)


if __name__ == "__main__":
    unittest.main()
