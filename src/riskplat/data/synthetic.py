"""Synthetic transaction generator with the IEEE-CIS raw column schema.

The data is fake. It has learnable fraud signal plus noise so that models can be trained,
validated and monitored offline (no Kaggle download). Signal sources:

* high ``TransactionAmt`` relative to the card's usual amount,
* bursts of transactions on one card within a few hours (card testing),
* riskier ``ProductCD`` and e-mail domains, night-time hours,
* higher ``C1``, ``C2``, ``C13``, ``C14`` counts and younger cards (lower ``D1``) on fraud rows.

Cards repeat across rows, so per-card history features are meaningful. Output is deterministic
for a given seed. The latent risk model lives only here; it does not compute model features.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from riskplat.config import load_config
from riskplat.data import schema

logger = logging.getLogger(__name__)

DEFAULT_N_DAYS = 182
DEFAULT_ROWS_PER_DAY = 300
DEFAULT_SEED = 42
DEFAULT_FRAUD_RATE = 0.035
OUTPUT_FILENAME = "transactions.parquet"

SECONDS_PER_DAY = 86_400
FIRST_TRANSACTION_ID = 2_987_000
ROWS_PER_CARD = 25  # average, controls how often cards repeat

# Fraud bursts (card testing): several transactions on one card within a short window.
BURST_ROW_SHARE = 0.014  # share of all rows that belong to bursts
BURST_MIN_SIZE = 2
BURST_MAX_SIZE = 6
BURST_WINDOW_SECONDS = 3 * 3600
BURST_FRAUD_PROBABILITY = 0.8
BURST_LOG_AMOUNT_MEAN = 1.1  # log of amount / card mean amount

# Latent risk of non-burst rows (logit scale).
LOG_AMOUNT_SD = 0.5
AMOUNT_COEF = 1.3
NIGHT_COEF = 0.6
NIGHT_LAST_HOUR = 5
NOISE_SD = 1.5
PRODUCT_EFFECT = {"W": 0.0, "C": 0.9, "H": 0.1, "R": -0.3, "S": -0.2}
RISKY_DOMAINS = {"anonymous.com", "protonmail.com", "mail.com"}
RISKY_DOMAIN_EFFECT = 1.2
MISSING_DOMAIN_EFFECT = 0.3

PRODUCTS = ["W", "C", "R", "H", "S"]
PRODUCT_P_NORMAL = [0.74, 0.12, 0.07, 0.06, 0.01]
PRODUCT_P_BURST = [0.45, 0.40, 0.05, 0.07, 0.03]

EMAIL_DOMAINS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "anonymous.com",
    "aol.com",
    "outlook.com",
    "icloud.com",
    "comcast.net",
    "protonmail.com",
    "mail.com",
]
EMAIL_P = [0.45, 0.22, 0.10, 0.05, 0.05, 0.05, 0.03, 0.03, 0.01, 0.01]
P_EMAIL_MISSING = 0.15
R_EMAIL_MISSING = 0.75

# C columns: (name, offset, scale on the card baseline, relative increase on fraud rows)
C_COLUMNS = [
    ("C1", 1, 1.0, 1.0),
    ("C2", 1, 1.0, 0.9),
    ("C4", 0, 0.1, 0.0),
    ("C5", 0, 0.1, 0.0),
    ("C6", 1, 1.0, 0.3),
    ("C7", 0, 0.15, 0.5),
    ("C8", 0, 0.15, 0.5),
    ("C9", 1, 0.8, 0.1),
    ("C10", 0, 0.15, 0.5),
    ("C11", 1, 0.8, 0.1),
    ("C12", 0, 0.15, 0.5),
    ("C13", 1, 3.0, 0.7),
    ("C14", 1, 1.0, 0.5),
]

FRAUD_CARD_AGE_FACTOR = 0.6
D_MISSING = {"D1": 0.002, "D2": 0.47, "D3": 0.45, "D4": 0.28, "D10": 0.13, "D15": 0.15}
DEVICE_MISSING = 0.77
P_MOBILE_NORMAL = 0.50
P_MOBILE_FRAUD = 0.65


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _solve_intercept(base_logit: np.ndarray, target_rate: float) -> float:
    """Find b so that mean(sigmoid(base_logit + b)) equals target_rate (bisection)."""
    low, high = -30.0, 30.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if _sigmoid(base_logit + mid).mean() < target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _with_missing(rng: np.random.Generator, values: np.ndarray, missing_rate: float) -> np.ndarray:
    """Return a float copy of ``values`` with NaN at random positions."""
    out = values.astype("float64")
    out[rng.random(len(out)) < missing_rate] = np.nan
    return out


def _string_choice(
    rng: np.random.Generator, options: list[str], p: list[float], size: int, missing_rate: float
) -> np.ndarray:
    """Draw strings with probabilities ``p`` and ``None`` with ``missing_rate``."""
    out = rng.choice(np.array(options, dtype=object), size=size, p=p)
    out[rng.random(size) < missing_rate] = None
    return out


def _make_cards(rng: np.random.Generator, n_cards: int) -> dict[str, np.ndarray]:
    """Per-card attributes that stay fixed across that card's transactions."""
    card1 = rng.permutation(np.arange(1000, 1000 + max(2 * n_cards, 17_400)))[:n_cards]
    addr1 = _with_missing(rng, rng.integers(100, 541, n_cards), 0.11)
    addr2 = rng.choice(
        [87.0, 60.0, 96.0, 32.0, 65.0], size=n_cards, p=[0.88, 0.04, 0.03, 0.03, 0.02]
    )
    addr2[np.isnan(addr1)] = np.nan
    activity = rng.gamma(0.7, 1.0, n_cards) + 0.05
    return {
        "card1": card1.astype("int64"),
        "card2": _with_missing(rng, rng.integers(100, 600, n_cards), 0.015),
        "card3": _with_missing(
            rng,
            rng.choice(
                [150.0, 185.0, 144.0, 117.0, 119.0], size=n_cards, p=[0.88, 0.06, 0.03, 0.02, 0.01]
            ),
            0.005,
        ),
        "card4": _string_choice(
            rng,
            ["visa", "mastercard", "american express", "discover"],
            [0.65, 0.32, 0.02, 0.01],
            n_cards,
            0.003,
        ),
        "card5": _with_missing(
            rng,
            rng.choice(
                [226.0, 224.0, 166.0, 102.0, 117.0, 138.0, 137.0, 195.0],
                size=n_cards,
                p=[0.30, 0.25, 0.15, 0.10, 0.07, 0.06, 0.04, 0.03],
            ),
            0.007,
        ),
        "card6": _string_choice(
            rng,
            ["debit", "credit", "debit or credit", "charge card"],
            [0.74, 0.25, 0.005, 0.005],
            n_cards,
            0.0,
        ),
        "addr1": addr1,
        "addr2": addr2,
        "P_emaildomain": _string_choice(rng, EMAIL_DOMAINS, EMAIL_P, n_cards, P_EMAIL_MISSING),
        "mean_amount": np.exp(rng.normal(3.8, 0.8, n_cards)),
        "activity": activity / activity.sum(),
        "age_days": rng.integers(0, 600, n_cards).astype("float64"),
        "c_base": rng.gamma(2.0, 0.6, n_cards),
    }


def _make_bursts(
    rng: np.random.Generator, n_days: int, rows_per_day: int, n_cards: int
) -> pd.DataFrame:
    """Burst rows: day, TransactionDT and card index. At most ``rows_per_day`` per day."""
    mean_size = (BURST_MIN_SIZE + BURST_MAX_SIZE) / 2
    attacks_per_day = rng.poisson(rows_per_day * BURST_ROW_SHARE / mean_size, n_days)
    n_attacks = int(attacks_per_day.sum())
    attack_day = np.repeat(np.arange(n_days), attacks_per_day)
    attack_start = rng.integers(0, SECONDS_PER_DAY - BURST_WINDOW_SECONDS, n_attacks)
    attack_card = rng.integers(0, n_cards, n_attacks)
    attack_size = rng.integers(BURST_MIN_SIZE, BURST_MAX_SIZE + 1, n_attacks)

    day = np.repeat(attack_day, attack_size)
    start = np.repeat(attack_start, attack_size)
    card = np.repeat(attack_card, attack_size)
    offset = rng.integers(0, BURST_WINDOW_SECONDS, len(day))
    bursts = pd.DataFrame({"day": day, "dt": day * SECONDS_PER_DAY + start + offset, "card": card})
    keep = bursts.groupby("day").cumcount() < rows_per_day
    return bursts[keep].reset_index(drop=True)


def _make_normal_rows(
    rng: np.random.Generator, n_days: int, rows_per_day: int, burst_per_day: np.ndarray, cards: dict
) -> pd.DataFrame:
    counts = rows_per_day - burst_per_day
    day = np.repeat(np.arange(n_days), counts)
    hour_weights = 1.0 + 0.7 * np.cos(2 * np.pi * (np.arange(24) - 15) / 24)
    hour = rng.choice(24, size=len(day), p=hour_weights / hour_weights.sum())
    dt = day * SECONDS_PER_DAY + hour * 3600 + rng.integers(0, 3600, len(day))
    card = rng.choice(len(cards["card1"]), size=len(day), p=cards["activity"])
    return pd.DataFrame({"day": day, "dt": dt, "card": card})


def generate(
    n_days: int = DEFAULT_N_DAYS,
    rows_per_day: int = DEFAULT_ROWS_PER_DAY,
    seed: int = DEFAULT_SEED,
    fraud_rate: float = DEFAULT_FRAUD_RATE,
) -> pd.DataFrame:
    """Generate ``n_days * rows_per_day`` transactions with the raw schema.

    Every day ``0 .. n_days - 1`` has exactly ``rows_per_day`` rows. The result is sorted by
    ``TransactionDT`` and ``TransactionID`` increases with time. Same arguments give the same
    output.
    """
    if n_days < 1 or rows_per_day < 1:
        raise ValueError("n_days and rows_per_day must be >= 1")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)
    total = n_days * rows_per_day
    n_cards = max(50, total // ROWS_PER_CARD)
    cards = _make_cards(rng, n_cards)

    bursts = _make_bursts(rng, n_days, rows_per_day, n_cards)
    burst_per_day = np.bincount(bursts["day"], minlength=n_days)
    normal = _make_normal_rows(rng, n_days, rows_per_day, burst_per_day, cards)
    bursts["is_burst"] = True
    normal["is_burst"] = False
    rows = pd.concat([normal, bursts], ignore_index=True)
    rows = rows.sort_values("dt", kind="stable").reset_index(drop=True)

    n = len(rows)
    card = rows["card"].to_numpy()
    dt = rows["dt"].to_numpy().astype("int64")
    is_burst = rows["is_burst"].to_numpy()
    hour = (dt // 3600) % 24

    # Amount relative to the card's usual amount.
    log_ratio = np.where(
        is_burst,
        rng.normal(BURST_LOG_AMOUNT_MEAN, LOG_AMOUNT_SD, n),
        rng.normal(0.0, LOG_AMOUNT_SD, n),
    )
    amount = np.clip(np.round(cards["mean_amount"][card] * np.exp(log_ratio), 2), 0.5, 10_000.0)

    product = np.where(
        is_burst,
        rng.choice(PRODUCTS, size=n, p=PRODUCT_P_BURST),
        rng.choice(PRODUCTS, size=n, p=PRODUCT_P_NORMAL),
    )
    p_domain = cards["P_emaildomain"][card]

    # Fraud label: bursts are mostly fraud; other rows follow a noisy latent risk.
    domain_effect = np.array(
        [
            MISSING_DOMAIN_EFFECT
            if d is None
            else RISKY_DOMAIN_EFFECT
            if d in RISKY_DOMAINS
            else 0.0
            for d in p_domain
        ]
    )
    logit = (
        AMOUNT_COEF * log_ratio / LOG_AMOUNT_SD
        + np.vectorize(PRODUCT_EFFECT.get)(product)
        + domain_effect
        + NIGHT_COEF * (hour <= NIGHT_LAST_HOUR)
        + rng.normal(0.0, NOISE_SD, n)
    )
    n_normal = int((~is_burst).sum())
    expected_burst_fraud = BURST_FRAUD_PROBABILITY * int(is_burst.sum())
    normal_target = np.clip((fraud_rate * n - expected_burst_fraud) / max(n_normal, 1), 0.001, 0.5)
    intercept = _solve_intercept(logit[~is_burst], float(normal_target))
    fraud_probability = np.where(is_burst, BURST_FRAUD_PROBABILITY, _sigmoid(logit + intercept))
    fraud = (rng.random(n) < fraud_probability).astype("int64")
    is_fraud = fraud.astype(bool)

    data: dict[str, np.ndarray] = {
        schema.ID_COLUMN: FIRST_TRANSACTION_ID + np.arange(n, dtype="int64"),
        schema.TIME_COLUMN: dt,
        schema.LABEL_COLUMN: fraud,
        "TransactionAmt": amount,
        "ProductCD": product.astype(object),
        "card1": cards["card1"][card],
        "card2": cards["card2"][card],
        "card3": cards["card3"][card],
        "card4": cards["card4"][card],
        "card5": cards["card5"][card],
        "card6": cards["card6"][card],
        "addr1": cards["addr1"][card],
        "addr2": cards["addr2"][card],
        "P_emaildomain": p_domain,
        "R_emaildomain": _string_choice(rng, EMAIL_DOMAINS, EMAIL_P, n, R_EMAIL_MISSING),
    }

    baseline = cards["c_base"][card]
    for name, offset, scale, fraud_increase in C_COLUMNS:
        lam = baseline * scale * (1.0 + fraud_increase * fraud)
        data[name] = (offset + rng.poisson(lam)).astype("float64")

    # D columns: days since events. Fraud rows are on younger cards.
    age = cards["age_days"][card] * np.where(is_fraud, FRAUD_CARD_AGE_FACTOR, 1.0)
    d1 = np.floor(np.maximum(0.0, age + rng.normal(0.0, 10.0, n)))
    data["D1"] = _with_missing(rng, d1, D_MISSING["D1"])
    data["D2"] = _with_missing(rng, np.maximum(0.0, d1 - rng.integers(0, 30, n)), D_MISSING["D2"])
    data["D3"] = _with_missing(rng, np.floor(rng.exponential(15.0, n)), D_MISSING["D3"])
    data["D4"] = _with_missing(
        rng, np.floor(np.maximum(0.0, 0.8 * age + rng.normal(0.0, 15.0, n))), D_MISSING["D4"]
    )
    data["D10"] = _with_missing(rng, np.floor(rng.exponential(40.0, n)), D_MISSING["D10"])
    data["D15"] = _with_missing(
        rng, np.floor(np.maximum(0.0, 0.9 * age + rng.normal(0.0, 20.0, n))), D_MISSING["D15"]
    )

    mobile = rng.random(n) < np.where(is_fraud, P_MOBILE_FRAUD, P_MOBILE_NORMAL)
    device = np.where(mobile, "mobile", "desktop").astype(object)
    device[rng.random(n) < DEVICE_MISSING] = None
    data["DeviceType"] = device

    frame = pd.DataFrame({name: data[name] for name in schema.RAW_COLUMNS})
    return frame.astype(schema.DTYPES)


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to ``path`` (overwrite) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic transactions (parquet).")
    parser.add_argument("--n-days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--rows-per-day", type=int, default=DEFAULT_ROWS_PER_DAY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=None, help="default: data/synthetic")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    output = args.output or load_config().synthetic_dir / OUTPUT_FILENAME
    df = generate(n_days=args.n_days, rows_per_day=args.rows_per_day, seed=args.seed)
    write_parquet(df, output)
    logger.info(
        "synthetic_data_written path=%s rows=%d fraud_rate=%.4f days=%d seed=%d",
        output,
        len(df),
        df[schema.LABEL_COLUMN].mean(),
        args.n_days,
        args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
