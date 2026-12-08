# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numba==0.63.1",
#     "numpy==2.0.2",
#     "pandas==2.3.3",
#     "psycopg2-binary==2.9.12",
#     "py-lets-be-rational==1.0.1",
#     "py-vollib==1.0.1",
#     "py-vollib-vectorized==0.1.1",
#     "python-dotenv==1.2.1",
#     "torch==2.14.0",
# ]
# ///
"""Build the option surfaces of the implied volatility experiment from OptionMetrics on WRDS.

Writes one folder per index into ``NSV_DATA_DIR``, named by :func:`cache_key`, with ``manifest.json`` and one
snapshot per market date of the AM settled, positive bid, out of the money quotes, as read by
:class:`experiments.vol_autodec.dataset.IndexOptionDataset`. Needs ``WRDS_USERNAME`` and ``WRDS_PASSWORD``.
"""

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import torch
from py_vollib_vectorized import vectorized_implied_volatility_black, vectorized_vega

log = logging.getLogger(__name__)

UNDERLYINGS = ("SPX", "NDX", "RUT", "DJX")
YEARS = (2020, 2021, 2022, 2023, 2024, 2025)
MIN_PAIR_COUNT = 8
CACHE_VERSION = 1
DATE_FORMAT = "%Y-%m-%d"


def cache_key(underlying: str, years: tuple[int, ...]) -> str:
    """Folder name of the surfaces of ``underlying`` over ``years``."""
    payload = {"version": CACHE_VERSION, "underlying": underlying, "years": years}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def connect():
    """WRDS PostgreSQL connection from ``WRDS_USERNAME`` and ``WRDS_PASSWORD``."""
    return psycopg2.connect(
        host="wrds-pgdata.wharton.upenn.edu",
        port=9737,
        dbname="wrds",
        user=os.environ["WRDS_USERNAME"],
        password=os.environ["WRDS_PASSWORD"],
        sslmode="require",
        application_name="nsv",
    )


def raw_sql(connection, query: str, params: dict) -> pd.DataFrame:
    with connection.cursor() as cursor:
        cursor.execute(query, params)
        columns = [description[0] for description in cursor.description]
        return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)


def resolve_secid(connection, underlying: str) -> int:
    secid, = raw_sql(connection, "select distinct secid from optionm.securd where ticker = %(ticker)s", {"ticker": underlying})["secid"].to_numpy()
    return int(secid)


def normalize_chunk(data: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "date": "quote_datetime",
        "exdate": "expiry_datetime",
        "strike_price": "strike",
        "cp_flag": "option_type",
        "best_bid": "bid",
        "best_offer": "ask",
    }
    return data.assign(strike_price=lambda frame: frame["strike_price"] / 1000).rename(columns=columns)[list(columns.values())]


def process_data(data: pd.DataFrame) -> pd.DataFrame:
    """Process one raw yearly chunk into model observations."""
    return (
        data
        .dropna(subset=["expiry_datetime", "quote_datetime", "strike", "option_type", "bid", "ask"])
        .astype({
            "quote_datetime": "datetime64[ns]",
            "expiry_datetime": "datetime64[ns]",
            "strike": float,
            "option_type": "str",
            "bid": float,
            "ask": float,
        })
        .query("bid < ask and ask > 0 and bid > 0")
        .pipe(add_time_to_expiry)
        .query("time_to_expiry > 0")
        .pipe(add_mid)
        .sort_values(by=["quote_datetime", "expiry_datetime", "strike"])
        .pipe(add_forward)
        .pipe(drop_otm)
        .pipe(add_implied_volatility)
        .dropna()
        .set_index(["quote_datetime", "expiry_datetime"])
    )


def add_time_to_expiry(data: pd.DataFrame) -> pd.DataFrame:
    """Add ACT/365 time to expiry."""
    data["time_to_expiry"] = (data["expiry_datetime"] - data["quote_datetime"]).dt.total_seconds() / (365 * 24 * 60 * 60)
    return data


def add_mid(data: pd.DataFrame) -> pd.DataFrame:
    """Add arithmetic mid prices."""
    data["mid"] = (data["bid"] + data["ask"]) / 2
    return data


def add_forward(data: pd.DataFrame) -> pd.DataFrame:
    """Add box spread discount factors and put call parity forwards."""
    results = []
    for (quote_datetime, expiry_datetime), group in data.groupby(["quote_datetime", "expiry_datetime"]):
        pivot = group.pivot(columns="option_type", index="strike", values="mid").dropna()
        if pivot.shape[0] < MIN_PAIR_COUNT or pivot.shape[1] < 2:
            continue
        strikes = pivot.index.values
        call_prices = pivot["C"].values
        put_prices = pivot["P"].values
        strikes_diff = strikes[np.newaxis, :] - strikes[:, np.newaxis]
        calls_outer = call_prices[:, np.newaxis] - call_prices[np.newaxis, :]
        puts_outer = put_prices[np.newaxis, :] - put_prices[:, np.newaxis]
        box_values = calls_outer + puts_outer
        mask = np.triu(np.ones_like(strikes_diff, dtype=bool), k=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            discount_factors_all = box_values / strikes_diff
        discount_factor = np.median(discount_factors_all[mask])
        call_put_diff = call_prices - put_prices
        forwards = strikes + call_put_diff / discount_factor
        underlying_forward = forwards[np.argmin(np.abs(call_put_diff))]
        results.append({
            "quote_datetime": quote_datetime,
            "expiry_datetime": expiry_datetime,
            "underlying_forward": underlying_forward,
            "discount_factor": discount_factor,
        })
    if not results:
        data["underlying_forward"] = np.nan
        data["discount_factor"] = np.nan
        return data
    return pd.merge(data, pd.DataFrame(results), on=["quote_datetime", "expiry_datetime"], how="left")


def drop_otm(data: pd.DataFrame) -> pd.DataFrame:
    """Keep out of the money calls and puts and remove the option type column."""
    calls = data[data["option_type"] == "C"]
    puts = data[data["option_type"] == "P"]
    calls = calls.loc[calls["strike"] > calls["underlying_forward"]]
    puts = puts.loc[puts["strike"] <= puts["underlying_forward"]]
    return pd.concat((calls, puts)).drop(columns="option_type").sort_values(by=["quote_datetime", "expiry_datetime", "strike"])


def add_implied_volatility(data: pd.DataFrame) -> pd.DataFrame:
    """Add log moneyness, bid, mid and ask implied volatilities and vegas."""
    data["log_moneyness"] = np.log(data["strike"] / data["underlying_forward"])
    forward = data["underlying_forward"]
    strike = data["strike"]
    tau = data["time_to_expiry"]
    rate = -np.log(data["discount_factor"]) / tau
    flag = np.full(strike.shape, fill_value="c")
    flag[strike <= forward] = "p"
    for side in ("mid", "bid", "ask"):
        data[f"implied_volatility_{side}"] = vectorized_implied_volatility_black(data[side], forward, strike, rate, tau, flag, return_as="array")
    spot = data["discount_factor"] * forward
    for side in ("mid", "bid", "ask"):
        data[f"vega_{side}"] = vectorized_vega(flag, spot, strike, tau, rate, data[f"implied_volatility_{side}"].values, return_as="array")
    return data


def write_snapshot(underlying: str, snapshot: pd.DataFrame, as_of: pd.Timestamp, path: Path) -> None:
    payload = {
        "underlying": underlying,
        "quote_datetime": as_of.to_numpy(),
        "expiry_datetimes": snapshot.index.get_level_values("expiry_datetime").values,
    } | {key: torch.tensor(snapshot[key].values, dtype=torch.float32) for key in snapshot.keys()}
    torch.save(payload, path)


def build(underlying: str, years: tuple[int, ...], path: Path) -> None:
    """Query, process and write the surfaces of ``underlying`` over ``years`` into the new folder ``path``."""
    (path / "snapshots").mkdir()
    snapshots = []
    last_as_of = None
    connection = connect()
    try:
        secid = resolve_secid(connection, underlying)
        for year in years:
            log.info("Querying optionm.opprcd%d for %s (secid=%d)", year, underlying, secid)
            raw = raw_sql(
                connection,
                f"select date, exdate, cp_flag, strike_price, best_bid, best_offer from optionm.opprcd{year} "
                f"where secid = %(secid)s and am_settlement = 1",
                {"secid": secid},
            )
            for as_of, snapshot in process_data(normalize_chunk(raw)).groupby("quote_datetime", sort=False):
                as_of = pd.Timestamp(as_of)
                if last_as_of is not None and as_of <= last_as_of:
                    raise ValueError("yearly WRDS chunks overlap or are not ordered by quote date")
                last_as_of = as_of
                relative_path = Path("snapshots") / f"{len(snapshots):06d}.pt"
                write_snapshot(underlying, snapshot, as_of, path / relative_path)
                snapshots.append({"as_of": as_of.strftime(DATE_FORMAT), "file": relative_path.as_posix(), "rows": len(snapshot)})
    finally:
        connection.close()
    manifest = {"version": CACHE_VERSION, "underlying": underlying, "years": years, "snapshots": snapshots}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def download(data_dir: Path, underlying: str, years: tuple[int, ...]) -> None:
    """:func:`build` into a temporary folder, moved to ``data_dir / cache_key`` when complete; skipped if it exists."""
    target = data_dir / cache_key(underlying, years)
    if target.exists():
        log.info("Skipping %s: %s exists", underlying, target)
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".build-", dir=data_dir))
    try:
        build(underlying, years, temporary)
        os.replace(temporary, target)
    except BaseException:
        shutil.rmtree(temporary)
        raise


def main() -> None:
    data_dir = Path(os.environ["NSV_DATA_DIR"])
    for underlying in UNDERLYINGS:
        download(data_dir, underlying, YEARS)


if __name__ == "__main__":
    from dotenv import load_dotenv

    os.chdir(Path(__file__).resolve().parent)
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    main()
