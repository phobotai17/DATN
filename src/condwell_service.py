"""Service layer for offline evaluation and realtime ConDwell-GRU forecasting."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.conservative_gru import ConservativeGRU, age_stock
from src.visit_forecast import DwellModel, Visit, VisitSession

STEP_S = 2
AGE_BINS = 31
HISTORY_MIN = 15
HORIZON_MIN = 3
STEPS_PER_MIN = 60 // STEP_S
BLEND_ALPHA = 0.5
EMA_DECAY = 0.3
EMA_GAIN = 1.0


def _load_session(events_source, *, duration_s=None):
    if isinstance(events_source, (str, Path)):
        with Path(events_source).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = list(events_source)
    if not rows:
        raise ValueError("Chưa có sự kiện vào/ra nút giao.")

    max_t = max(float(r["time_s"]) for r in rows if r.get("time_s") not in (None, ""))
    end_s = float(duration_s) if duration_s is not None else max_t
    minutes = max(1, int(end_s // 60))
    cap_s = float(minutes * 60)

    lanes = sorted({(r.get("entry_lane_id") or "unknown").strip() or "unknown" for r in rows})
    lane_idx = {name: i for i, name in enumerate(lanes)}

    active = {}
    visits = []
    for r in rows:
        t = float(r["time_s"])
        if t >= cap_s:
            continue
        tid = r["track_id"]
        ev = r.get("event", "").strip().lower()
        lane = (r.get("entry_lane_id") or "unknown").strip() or "unknown"
        origin = lane_idx.get(lane, 0)
        if ev == "enter":
            active[tid] = (t, origin)
        elif ev == "exit":
            start, orig = active.pop(tid, (0.0, origin))
            if t > start:
                visits.append(Visit(track_id=tid, start=start, end=t, origin=orig,
                                    observed_entry=start > 0.0, observed_exit=True))
    for tid, (start, orig) in active.items():
        if cap_s > start:
            visits.append(Visit(track_id=tid, start=start, end=cap_s, origin=orig,
                                observed_entry=start > 0.0, observed_exit=False))

    if not visits:
        raise ValueError("Không có lượt xe hợp lệ trong khoảng thời gian đã chọn.")
    session = VisitSession(visits, minutes=minutes, groups=len(lanes))
    return session, cap_s


def _fit_dwell_priors(session: VisitSession):
    """Fit Kaplan-Meier discrete hazard, equilibrium age distribution, and mean dwell time (minutes)."""
    groups = session.groups
    try:
        dm = DwellModel.fit([session], step_seconds=STEP_S)
        ages = np.arange(AGE_BINS + 1) * STEP_S
        hazards, eqs, taus = [], [], []
        for g in range(groups):
            surv = np.exp(dm._log_at(ages, g))
            h = np.clip(1.0 - surv[1:] / np.maximum(surv[:-1], 1e-8), 0.001, 0.999)
            eq = surv[:-1] / max(float(surv[:-1].sum()), 1e-8)
            tau = max(float(surv[:-1].sum()) * STEP_S / 60.0, 0.05)
            hazards.append(h)
            eqs.append(eq)
            taus.append(tau)
        return (
            torch.tensor(np.stack(hazards), dtype=torch.float32),
            torch.tensor(np.stack(eqs), dtype=torch.float32),
            torch.tensor(taus, dtype=torch.float32),
        )
    except ValueError:
        return (
            torch.full((groups, AGE_BINS), 0.15, dtype=torch.float32),
            torch.full((groups, AGE_BINS), 1.0 / AGE_BINS, dtype=torch.float32),
            torch.full((groups,), 0.25, dtype=torch.float32),
        )


def _build_windows(session, end_s, *, history_min=HISTORY_MIN):
    total_mins = int(end_s // 60)
    if total_mins < history_min + HORIZON_MIN + 2:
        raise ValueError(f"Cần ít nhất {history_min + HORIZON_MIN + 2} phút dữ liệu (hiện có {total_mins} phút).")
    obs_min = session.minutes.astype(np.float32)
    arr_min = session.flows[:, : session.groups].astype(np.float32)

    X_hist, X_init, X_arr3m, Y_occ, Y_arr, origins = [], [], [], [], [], []
    for origin_m in range(history_min, total_mins - HORIZON_MIN + 1):
        hist = obs_min[origin_m - history_min : origin_m]
        arr3m = arr_min[max(0, origin_m - 3) : origin_m].mean(axis=0)
        X_hist.append(hist)
        X_init.append(session.active(origin_m))
        X_arr3m.append(arr3m)
        Y_occ.append(obs_min[origin_m : origin_m + HORIZON_MIN])
        Y_arr.append(arr_min[origin_m : origin_m + HORIZON_MIN])
        origins.append(origin_m)
    return (
        torch.tensor(np.stack(X_hist), dtype=torch.float32),
        X_init,
        torch.tensor(np.stack(X_arr3m), dtype=torch.float32),
        torch.tensor(np.stack(Y_occ), dtype=torch.float32),
        torch.tensor(np.stack(Y_arr), dtype=torch.float32),
        origins,
    )


def _train_condwell(X_hist, X_init, Y_occ, Y_arr, train_session, epochs=40, seed=42):
    torch.manual_seed(seed)
    hazard, age_dist, tau_min = _fit_dwell_priors(train_session)
    init_stocks = torch.stack([age_stock(ages, age_dist, STEP_S) for ages in X_init])

    model = ConservativeGRU(X_hist, Y_arr, hazard, STEP_S, learn_departures=False, multiscale=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_hist, init_stocks)
        pred_occ = out.occupancy.reshape(len(X_hist), HORIZON_MIN, STEPS_PER_MIN, -1).mean(dim=2)
        loss = torch.nn.functional.smooth_l1_loss(pred_occ, Y_occ)
        loss.backward()
        optimizer.step()
    return model.eval(), age_dist, tau_min


def _predict_causal(model, X_hist, X_init, X_arr3m, age_dist, tau_min, Y_occ=None):
    """Run ConDwell-GRU inference with 50/50 arrival blending and 3-min lagged causal EMA feedback."""
    ema = torch.zeros(model.groups, dtype=torch.float32)
    pred_by_idx = []
    with torch.inference_mode():
        for i in range(len(X_hist)):
            if Y_occ is not None and i >= HORIZON_MIN:
                e_lag = Y_occ[i - HORIZON_MIN].mean(dim=0) - pred_by_idx[i - HORIZON_MIN]
                ema = EMA_DECAY * e_lag + (1.0 - EMA_DECAY) * ema
            init_stock = age_stock(X_init[i], age_dist, STEP_S).unsqueeze(0)
            base = model(X_hist[i : i + 1], init_stock)
            a_gru = base.arrivals.reshape(1, HORIZON_MIN, STEPS_PER_MIN, -1).sum(dim=2)
            blend_adj = BLEND_ALPHA * (X_arr3m[i].view(1, 1, -1) - a_gru)
            ema_adj = (EMA_GAIN * ema / tau_min).view(1, 1, -1)
            out = model(X_hist[i : i + 1], init_stock, arrival_adjustment=blend_adj + ema_adj)
            occ_per_group = out.occupancy.reshape(HORIZON_MIN, STEPS_PER_MIN, -1).mean(dim=(0, 1))
            pred_by_idx.append(occ_per_group)
        if Y_occ is not None and len(X_hist) > 0:
            for j in range(max(0, len(X_hist) - HORIZON_MIN), len(X_hist)):
                e_lag = Y_occ[j].mean(dim=0) - pred_by_idx[j]
                ema = EMA_DECAY * e_lag + (1.0 - EMA_DECAY) * ema
    return torch.stack(pred_by_idx).sum(dim=-1).numpy(), ema


def run_condwell_offline(events_csv, *, train_ratio=0.7, epochs=40, seed=42):
    """Run chronological train/test evaluation of ConDwell-GRU on intersection_events.csv."""
    session, end_s = _load_session(events_csv)
    total_mins = int(end_s // 60)
    if total_mins >= HISTORY_MIN + HORIZON_MIN + 2:
        h_min = HISTORY_MIN
        note = ""
    elif total_mins >= 6 + HORIZON_MIN + 2:
        h_min = max(6, min(HISTORY_MIN, total_mins - HORIZON_MIN - 3))
        note = f" (cửa sổ lịch sử rút gọn {h_min} phút do bản ghi dài {total_mins} phút)"
    else:
        raise ValueError(f"Cần ít nhất 11 phút dữ liệu (khuyến nghị >= 20 phút; hiện có {total_mins} phút).")

    X_hist, X_init, X_arr3m, Y_occ, Y_arr, origins = _build_windows(session, end_s, history_min=h_min)
    split = max(2, int(len(origins) * train_ratio))
    if split >= len(origins):
        raise ValueError("Không đủ cửa sổ kiểm thử sau khi chia train/test.")

    train_session = session.clip(0, origins[split - 1] + HORIZON_MIN)
    model, age_dist, tau_min = _train_condwell(
        X_hist[:split], X_init[:split], Y_occ[:split], Y_arr[:split], train_session, epochs=epochs, seed=seed
    )
    preds, _ = _predict_causal(
        model, X_hist[split:], X_init[split:], X_arr3m[split:], age_dist, tau_min, Y_occ=Y_occ[split:]
    )
    acts = Y_occ[split:].sum(dim=-1).mean(dim=-1).numpy()
    err = preds - acts
    abs_err = np.abs(err)
    metrics_df = pd.DataFrame([{
        "Mô hình": "ConDwell-GRU",
        "Số cửa sổ test": len(acts),
        "MAE": round(float(np.mean(abs_err)), 4),
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "Bias": round(float(np.mean(err)), 4),
        "Within-1 (%)": round(float(np.mean(abs_err <= 1.0) * 100.0), 1),
    }])
    pred_df = pd.DataFrame({
        "origin_min": origins[split:],
        "target_min": [o + HORIZON_MIN for o in origins[split:]],
        "actual": np.round(acts, 3),
        "prediction": np.round(preds, 3),
    })
    status = f"Đã đánh giá ConDwell-GRU trên {len(acts)} cửa sổ (train {split} / test {len(acts)}).{note}"
    return metrics_df, pred_df, status


def predict_condwell_realtime(events_rows, *, current_time_s, epochs=25, seed=42):
    """Return 180s future [t, t+180s] ConDwell-GRU forecast of total intersection occupancy, or None during warmup."""
    if current_time_s < (HISTORY_MIN + HORIZON_MIN + 2) * 60:
        return None
    try:
        session, end_s = _load_session(events_rows, duration_s=current_time_s)
        X_hist, X_init, X_arr3m, Y_occ, Y_arr, _ = _build_windows(session, end_s)
        if len(X_hist) < 3:
            return None
        model, age_dist, tau_min = _train_condwell(
            X_hist, X_init, Y_occ, Y_arr, session, epochs=epochs, seed=seed
        )
        _, ema = _predict_causal(model, X_hist, X_init, X_arr3m, age_dist, tau_min, Y_occ=Y_occ)

        total_mins = int(end_s // 60)
        obs_min = session.minutes.astype(np.float32)
        arr_min = session.flows[:, : session.groups].astype(np.float32)
        hist_now = torch.tensor(obs_min[total_mins - HISTORY_MIN : total_mins], dtype=torch.float32).unsqueeze(0)
        arr3m_now = torch.tensor(arr_min[max(0, total_mins - 3) : total_mins].mean(axis=0), dtype=torch.float32)
        init_now = age_stock(session.active(total_mins), age_dist, STEP_S).unsqueeze(0)
        with torch.inference_mode():
            base = model(hist_now, init_now)
            a_gru = base.arrivals.reshape(1, HORIZON_MIN, STEPS_PER_MIN, -1).sum(dim=2)
            blend_adj = BLEND_ALPHA * (arr3m_now.view(1, 1, -1) - a_gru)
            ema_adj = (EMA_GAIN * ema / tau_min).view(1, 1, -1)
            out = model(hist_now, init_now, arrival_adjustment=blend_adj + ema_adj)
            pred = out.occupancy.reshape(HORIZON_MIN, STEPS_PER_MIN, -1).mean(dim=(0, 1)).sum().item()
        return max(0.0, float(pred))
    except Exception:
        return None
