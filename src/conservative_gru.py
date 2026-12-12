"""A trainable vehicle-count decoder with explicit origin and dwell age."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class VisitForecast(NamedTuple):
    arrivals: torch.Tensor
    departures: torch.Tensor
    occupancy: torch.Tensor
    end_stock: torch.Tensor


def age_stock(ages, age_distribution, step_seconds):
    """Put observed visits in age bins, with a pooled distribution for unknown ages."""
    stock = torch.zeros_like(age_distribution)
    for group, visits in enumerate(ages):
        for age in visits:
            if age is None:
                stock[group] += age_distribution[group]
            else:
                age_bin = min(int(age / step_seconds), stock.shape[1] - 1)
                stock[group, age_bin] += 1
    return stock


def decode_visits(stock, arrivals, stay, half_step_stay=None):
    """Roll the expected vehicle stock forward; the last age bin collects older visits."""
    occupancy, departures, end_stock = [], [], []
    if half_step_stay is None:
        half_step_stay = stay[..., 0].sqrt()
    for entered, retention, half_step in zip(arrivals.unbind(1), stay.unbind(1),
                                            half_step_stay.unbind(1), strict=True):
        remaining = stock * retention
        # Vehicles enter at the midpoint, so their first exposure lasts half a step.
        new_remaining = entered * half_step
        departures.append((stock - remaining).sum(-1) + entered - new_remaining)
        occupancy.append((stock + remaining).sum(-1) / 2 + (entered + new_remaining) / 4)
        stock = torch.cat((new_remaining.unsqueeze(-1), remaining[..., :-2],
                           remaining[..., -2:].sum(-1, keepdim=True)), dim=-1)
        end_stock.append(stock.sum(-1))
    return VisitForecast(arrivals, torch.stack(departures, 1), torch.stack(occupancy, 1),
                         torch.stack(end_stock, 1))


class ConservativeGRU(nn.Module):
    """Predict arrival rates and departure probabilities from a shared GRU encoder."""

    def __init__(self, observed, arrivals, hazard, step_seconds, *, learn_departures=True, multiscale=False):
        super().__init__()
        self.steps_per_minute = 60 // step_seconds
        self.groups = hazard.shape[0]
        self.multiscale = multiscale
        self.register_buffer("center", observed.mean(0))
        self.register_buffer("scale", observed.std(0, unbiased=False).clamp_min(1))
        self.register_buffer("arrival_scale", arrivals.mean((0, 1)).clamp_min(1))
        self.age_logits = nn.Parameter(hazard.clamp(.001, .999).logit(), requires_grad=learn_departures)
        self.memory = nn.GRU(observed.shape[-1], 16, batch_first=True)
        self.arrival_head = nn.Linear(16, 3 * self.groups)
        self.departure_head = nn.Linear(16, 3 * self.groups).requires_grad_(learn_departures)
        with torch.no_grad():
            self.arrival_head.weight.zero_()
            normalized_arrivals = (arrivals.mean(0) / self.arrival_scale).clamp_min(.01)
            self.arrival_head.bias.copy_(torch.expm1(normalized_arrivals).log().flatten())
            self.departure_head.weight.zero_()
            self.departure_head.bias.zero_()

    def forward(self, history, initial, arrival_adjustment=None):
        normalized = (history - self.center) / self.scale
        _, state = self.memory(normalized)
        if self.multiscale:
            coarse = normalized.unflatten(1, (-1, 3)).mean(2)
            _, coarse_state = self.memory(coarse)
            state = (state + coarse_state) / 2
        state = state[-1]
        arrivals = F.softplus(self.arrival_head(state).reshape(-1, 3, self.groups)) * self.arrival_scale
        if arrival_adjustment is not None:
            arrivals = (arrivals + arrival_adjustment).clamp_min(0)
        arrival_steps = arrivals.repeat_interleave(self.steps_per_minute, dim=1) / self.steps_per_minute
        context = self.departure_head(state).reshape(-1, 3, self.groups, 1)
        stay_logits = -(self.age_logits + context)
        retention = torch.sigmoid(stay_logits)
        # Compute the half-step survival in log space to avoid sqrt(0) gradients.
        half_step = (0.5 * F.logsigmoid(stay_logits[..., 0])).exp()
        return decode_visits(initial, arrival_steps, retention.repeat_interleave(self.steps_per_minute, dim=1),
                             half_step.repeat_interleave(self.steps_per_minute, dim=1))
