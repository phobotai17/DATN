import unittest

import numpy as np

from src.visit_forecast import Visit, VisitSession, DwellModel, stock_flow


class VisitForecastTests(unittest.TestCase):
    def test_midpoint_flow_never_exits_more_vehicles_than_available(self):
        arrivals = np.array([[2], [0], [1]])
        requested = np.array([[0.], [9.], [9.]])
        occupancy, exits = stock_flow(np.array([1.]), arrivals, requested)
        np.testing.assert_allclose(exits[:, 0], [0, 3, 1])
        np.testing.assert_allclose(occupancy[:, 0], [2, 1.5, 0])

    def test_vehicle_arriving_mid_bin_only_contributes_for_half_the_bin(self):
        model = DwellModel(np.zeros((1, 1)), .1, 2)
        occupancy, _ = model.forecast([[]], np.array([[1]]), use_age=True)
        np.testing.assert_allclose(occupancy, [[.5]])

    def test_split_preserves_observed_occupancy_and_censors_crossing_visit(self):
        session = VisitSession([Visit('a', 0, 59.5, 61.5)], 2, 2)
        train = session.clip(0, 1)
        test = session.clip(1, 2)
        self.assertEqual(train.visits, [Visit('a', 0, 59.5, 60, observed_exit=False)])
        self.assertEqual(test.visits, [Visit('a', 0, 0, 1.5, observed_entry=False)])
        np.testing.assert_allclose(session.minutes, np.concatenate([train.minutes, test.minutes]))
        self.assertEqual(train.flows[0, 2], 0)
        self.assertEqual(test.flows[0, 0], 0)

    def test_current_stock_uses_only_points_before_issue(self):
        session = VisitSession([Visit('a', 0, 56, 60), Visit('b', 0, 60, 63)], 2, 2)
        self.assertEqual(session.active(1), [[4.], []])

    def test_expected_stock_conserves_forecast_arrivals_and_departures(self):
        training = VisitSession([Visit(str(i), 0, 10*i, 10*i + 6) for i in range(6)], 1, 2)
        model = DwellModel.fit([training])
        arrivals = np.zeros((12, 2))
        arrivals[1:4, 0] = 1
        occupancy, exits = model.forecast([[4.], [None]], arrivals, use_age=True)
        self.assertTrue(np.all(occupancy >= 0))
        self.assertTrue(np.all(exits >= 0))
        self.assertTrue(np.all(exits.cumsum(axis=0) <= arrivals.cumsum(axis=0) + 1 + 1e-9))
        self.assertTrue(np.all(exits.sum(axis=0) > 0))
        self.assertLess(occupancy[1, 0], model.forecast([[0.], [None]], arrivals, use_age=True)[0][1, 0])

    def test_right_censored_visits_do_not_count_as_departures(self):
        observed = Visit('observed', 0, 10, 14)
        missing = Visit('missing', 0, 20, 24, observed_exit=False)
        fast = DwellModel.fit([VisitSession([observed], 1, 1)])
        with_censoring = DwellModel.fit([VisitSession([observed, missing], 1, 1)])
        self.assertGreater(with_censoring.log_survival[2, 0], fast.log_survival[2, 0])


if __name__ == '__main__':
    unittest.main()
