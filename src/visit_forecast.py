"""Forecast expected junction occupancy from boundary flows and vehicle visits."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Visit:
    track_id: str
    origin: int
    start: float
    end: float
    observed_entry: bool = True
    observed_exit: bool = True


class VisitSession:
    def __init__(self, visits, minutes, groups):
        self.visits = visits
        self.duration = minutes * 60
        self.groups = groups
        for visit in visits:
            if not (0 <= visit.start < visit.end <= self.duration and 0 <= visit.origin < groups):
                raise ValueError(f"Invalid visit: {visit}")

        self.minutes = np.zeros((minutes, groups))
        self.flows = np.zeros((minutes, 2 * groups))
        for visit in visits:
            start_minute = int(visit.start // 60)
            end_minute = int(visit.end // 60)
            for minute in range(start_minute, min(minutes, end_minute + 1)):
                seconds = min(visit.end, (minute + 1) * 60) - max(visit.start, minute * 60)
                self.minutes[minute, visit.origin] += seconds / 60
            if visit.observed_entry:
                self.flows[start_minute, visit.origin] += 1
            if visit.observed_exit and end_minute < minutes:
                self.flows[end_minute, groups + visit.origin] += 1

    def clip(self, first_minute, stop_minute):
        start, stop = first_minute * 60, stop_minute * 60
        if not 0 <= start < stop <= self.duration:
            raise ValueError("Invalid time range")
        visits = [Visit(v.track_id, v.origin, max(v.start, start) - start,
                        min(v.end, stop) - start, v.observed_entry and v.start >= start,
                        v.observed_exit and v.end < stop)
                  for v in self.visits if v.start < stop and v.end > start]
        return VisitSession(visits, stop_minute - first_minute, self.groups)

    def active(self, minute):
        """The last visible stock before the first sample of the forecast interval."""
        second = minute * 60
        ages = [[] for _ in range(self.groups)]
        for visit in self.visits:
            if visit.start < second <= visit.end:
                ages[visit.origin].append(second - visit.start if visit.observed_entry else None)
        return ages


class FlowGRU(nn.Module):
    """Read 15 minute feature rows and predict three per-minute flow vectors."""

    def __init__(self, observed, target):
        super().__init__()
        self.register_buffer("center", observed.mean(0))
        self.register_buffer("scale", observed.std(0, unbiased=False).clamp_min(1))
        self.register_buffer("flow_scale", target.mean((0, 1)).clamp_min(1))
        self.memory = nn.GRU(observed.shape[-1], 16, batch_first=True)
        self.head = nn.Linear(16, 3 * len(self.flow_scale))
        # A train-mean starting point is stable when some directions are sparse.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_((target.mean(0) / self.flow_scale).reshape(-1))

    def forward(self, history):
        _, state = self.memory((history - self.center) / self.scale)
        return self.head(state[0]).reshape(-1, 3, len(self.flow_scale)) * self.flow_scale


def stock_flow(initial, arrivals, exits):
    """Integrate predicted flows with a feasible exit count and midpoint occupancy."""
    occupancy = np.zeros_like(arrivals, dtype=np.result_type(arrivals, np.float32))
    departures = np.zeros_like(occupancy)
    stock = initial
    for step, (entered, requested_exit) in enumerate(zip(arrivals, exits)):
        available = stock + entered
        departures[step] = np.minimum(available, requested_exit)
        next_stock = available - departures[step]
        occupancy[step] = (stock + next_stock) / 2
        stock = next_stock
    return occupancy, departures


class DwellModel:
    """Estimate conditional survival by origin with pooled discrete exit hazards."""

    def __init__(self, hazards, tail, step_seconds):
        self.step_seconds = step_seconds
        self.tail = tail
        self.log_survival = np.pad(np.log1p(-hazards).cumsum(axis=0), ((1, 0), (0, 0)))

    @classmethod
    def fit(cls, sessions, step_seconds=2):
        groups = sessions[0].groups
        visits = [v for session in sessions for v in session.visits if v.observed_entry]
        if not any(v.observed_exit for v in visits):
            raise ValueError("Dwell training requires observed exits")
        durations = np.array([
            (np.ceil if v.observed_exit else np.floor)((v.end - v.start) / step_seconds)
            for v in visits], dtype=int)
        exits = np.zeros((durations.max() + 1, groups))
        exposure_ends = np.zeros_like(exits)
        for visit, duration in zip(visits, durations):
            exposure_ends[duration, visit.origin] += 1
            if visit.observed_exit:
                exits[duration, visit.origin] += 1
        risk = exposure_ends[::-1].cumsum(axis=0)[::-1][1:]
        exits = exits[1:]
        prior = float(np.clip(exits.sum() / risk.sum(), .01, .99))
        pooled = (exits.sum(axis=1) + prior) / (risk.sum(axis=1) + 1)
        hazards = (exits + 4 * pooled[:, None]) / (risk + 4)
        return cls(hazards, prior, step_seconds)

    def _log_at(self, ages, group):
        curve = self.log_survival[:, group]
        idx = np.asarray(ages) / self.step_seconds
        last = len(curve) - 1
        return (np.interp(idx, np.arange(len(curve)), curve)
                + np.maximum(idx - last, 0) * np.log1p(-self.tail))

    def forecast(self, ages_by_group, arrivals, use_age):
        """Combine active visits and future arrival cohorts assuming mid-bin arrivals."""
        occupancy = np.zeros_like(arrivals, dtype=np.result_type(arrivals, np.float32))
        departures = np.zeros_like(occupancy)
        step = self.step_seconds
        boundaries = np.arange(len(arrivals) + 1) * step
        lag = boundaries[1:] - step / 2
        for group, ages in enumerate(ages_by_group):
            known = np.array([age for age in ages if age is not None and use_age])
            earlier = known[:, None]
            active = np.exp(self._log_at(earlier + boundaries, group)
                            - self._log_at(earlier, group)).sum(axis=0)
            unknown = len(ages) - len(known)
            if unknown:
                # Equilibrium remaining life integrates survival over possible ages.
                curve = np.exp(self._log_at(boundaries, group))
                tail_start = max(len(boundaries), len(self.log_survival))
                extra = np.exp(self._log_at(np.arange(len(boundaries), tail_start) * step, group))
                tail = np.exp(self._log_at(tail_start * step, group)) / self.tail
                remaining = curve[::-1].cumsum()[::-1] + extra.sum() + tail
                active += unknown * (remaining / remaining[0])

            remaining = np.exp(self._log_at(lag, group))
            arrived = arrivals[:, group]
            new = np.convolve(arrived, remaining)[:len(arrived)]
            end_stock = active + np.r_[0., new]
            # Arrivals are absent for the first half of their arrival bin.
            occupancy[:, group] = (end_stock[:-1] + end_stock[1:]) / 2
            occupancy[:, group] += arrived * (1 - remaining[0]) / 4
            departures[:, group] = np.maximum(0, end_stock[:-1] + arrived - end_stock[1:])
        return occupancy, departures
