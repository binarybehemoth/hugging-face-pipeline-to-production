"""Two synthetic series of the shop, and the error measure of 30.2."""
import numpy as np


def shop_series():
    """Tickets per hour (608 points) and orders per day (393)."""
    rng = np.random.default_rng(0)
    t = np.arange(512 + 96)
    hourly = (20 + 8 * np.sin(2 * np.pi * t / 24)
              + 4 * np.sin(2 * np.pi * t / 168)
              + rng.normal(0, 1.5, len(t)))
    d = np.arange(365 + 28)
    week = np.array([0, -5, -8, -6, 2, 14, 10])
    daily = (120 + 0.15 * d + 2.5 * week[d % 7]
             + rng.normal(0, 6, len(d)))
    daily[330:337] *= 1.6              # a sale week in the history
    return hourly, daily


def mae(forecast, truth):
    """Mean absolute error, the metric of every table in 30.2."""
    return float(np.mean(np.abs(np.asarray(forecast) - truth)))


def last_season(past, horizon, season):
    """The baseline: repeat the last season as the forecast."""
    reps = int(np.ceil(horizon / season))
    return np.tile(past[-season:], reps)[:horizon]
