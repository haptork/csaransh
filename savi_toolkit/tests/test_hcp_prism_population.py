import unittest

from savi.hcp_prism_population import annotate_prism_population


class PopulationTests(unittest.TestCase):
    def test_local_counts_and_periodic_segment(self):
        span = {"points": [[9.5, 5, 5], [0.5, 5, 5]]}
        cascade = {
            "lat_param": 1.0,
            "box": [10, 10, 10],
            "coords": [
                [0, 5.5, 5, 0, 0, 1, None, "vacancy cluster"],
                [0, 5.6, 5, 1, 0, 1],  # local V and I
                [5, 5, 5, 0, 0, 1],  # distant V
                [0, 5, 5, 0, 0, 0],  # not surviving
            ],
        }
        annotate_prism_population([span], cascade)
        rows = span["population"]["tubes"]
        self.assertEqual(
            [(r["vacancies"], r["interstitials"], r["net_deficit"]) for r in rows],
            [(1, 1, 0), (1, 1, 0)],
        )

    def test_invalid_or_missing_data_is_unresolved(self):
        span = {"points": [[0, 0, 0]]}
        annotate_prism_population([span], {"lat_param": 1, "box": [1, 1, 1]})
        self.assertEqual(span["population"]["status"], "unresolved")

    def test_empty_population(self):
        span = {"points": [[1, 1, 1]]}
        annotate_prism_population(
            [span], {"lat_param": 1, "box": [10, 10, 10], "coords": []}
        )
        self.assertEqual(span["population"]["tubes"][0]["net_deficit"], 0)


if __name__ == "__main__":
    unittest.main()
