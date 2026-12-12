import unittest

import torch

from src.conservative_gru import ConservativeGRU, age_stock, decode_visits


class ConservativeGRUTest(unittest.TestCase):
    def test_items_stay_in_their_origin_and_balance_each_step(self):
        initial = torch.tensor([[[0., 4., 2.], [1., 0., 3.]]])
        arrivals = torch.tensor([[[1., 2.], [0., 0.], [3., 1.]]])
        stay = torch.full((1, 3, 2, 3), .8)
        output = decode_visits(initial, arrivals, stay)
        prior = torch.cat((initial.sum(-1)[:, None], output.end_stock[:, :-1]), dim=1)
        torch.testing.assert_close(output.end_stock, prior + arrivals - output.departures)
        self.assertTrue((output.departures >= 0).all())
        self.assertTrue((output.departures <= prior + arrivals).all())

    def test_new_arrivals_contribute_only_during_second_half_of_step(self):
        initial = torch.zeros(1, 1, 3)
        output = decode_visits(initial, torch.tensor([[[2.]]]), torch.ones(1, 1, 1, 3))
        torch.testing.assert_close(output.occupancy, torch.tensor([[[1.]]]))
        torch.testing.assert_close(output.end_stock, torch.tensor([[[2.]]]))

    def test_unknown_age_retains_vehicle_mass_and_old_age_saturates(self):
        equilibrium = torch.tensor([[.5, .25, .25], [.25, .5, .25]])
        result = age_stock([[None, 1., 1000.], [2.]], equilibrium, 2)
        torch.testing.assert_close(result, torch.tensor([[1.5, .25, 1.25], [0., 1., 0.]]))

    def test_occupancy_gradient_reaches_arrivals_and_exit_hazards(self):
        history = torch.ones(2, 15, 6)
        arrivals = torch.full((2, 3, 2), 6.)
        model = ConservativeGRU(history.flatten(0, 1), arrivals, torch.full((2, 4), .2), 2)
        out = model(history, torch.ones(2, 2, 4))
        out.occupancy.mean().backward()
        self.assertEqual(out.arrivals.shape, (2, 90, 2))
        for layer in (model.arrival_head, model.departure_head):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.age_logits.grad.abs().sum().item(), 0)
