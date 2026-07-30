#!/usr/bin/env python
"""
Generate a Vietlott System-7 prediction (Markov Chain) and write result.txt.

A System-7 bet picks 7 main numbers instead of the game's required pick-size,
covering all C(7, pick_size) combinations in one bet; prize matching rules are unchanged.

Usage:
    python make_prediction.py --product power_655
    python make_prediction.py --product power_655 --predict-date 2026-05-13
    python make_prediction.py --product power_655 --index-from 0 --index-to 5
    python make_prediction.py --product power_655 --output my_result.txt
"""

import os
import smtplib
import sys
import time
from contextlib import contextmanager
from datetime import date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import pandas as pd
import click
import pendulum
import polars as pl
from loguru import logger

from machine_learning.strategies import MarkovChainStrategy
from vietlott.config.map_class import map_class_name
from vietlott.config.products import ProductConfig, get_config, product_config_map

# System-7: predict 7 main numbers instead of the game's required pick-size,
# covering all C(7, pick_size) combinations in a single bet. Prize rules unchanged.
SYSTEM_SIZE = 7


def _make_main(cls, df, cfg: ProductConfig, **kwargs):
    """Instantiate a strategy to predict SYSTEM_SIZE main numbers (System-7)."""
    model = cls(df, time_predict=1, min_val=cfg.min_value, max_val=cfg.max_value, **kwargs)
    model.number_predict = SYSTEM_SIZE
    return model


@contextmanager
def _timed(step: str):
    logger.info(f"[START] {step}")
    t0 = time.perf_counter()
    yield
    elapsed = time.perf_counter() - t0
    logger.info(f"[DONE ] {step}  ({elapsed:.2f}s)")


def _send_email(smtp_user: str, smtp_password: str, to: str, subject: str, body: str) -> None:
    msg = MIMEMultipart()
    msg["From"] = smtp_user
    msg["To"] = to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.sendmail(smtp_user, to, msg.as_string())


def _fetch_data(product: str, run_date: str, index_from: int, index_to) -> None:
    product_obj = map_class_name[product]()
    product_obj.crawl(
        run_date_str=run_date,
        index_from=index_from,
        index_to=index_to,
    )


def _normalize_result(value) -> list:
    """Flatten any result shape to a plain list of Python ints.

    Handles:
    - list/array of ints or int-like scalars  (power*, keno, bingo18)
    - dict of prize-category → list of str    (3d, 3d_pro)
    """
    if value is None:
        return []
    if isinstance(value, dict):
        nums = []
        for prizes in value.values():
            if isinstance(prizes, (list, tuple)):
                for v in prizes:
                    try:
                        nums.append(int(v))
                    except (ValueError, TypeError):
                        pass
        return nums
    try:
        return [int(v) for v in value]
    except (TypeError, ValueError):
        return []


def _load_data(product: str) -> pl.DataFrame:
    try:
        df = pl.read_ndjson(get_config(product).raw_path)
        if "date" not in df.columns:
            return df
        try:
            if df["date"].dtype in [pl.Date, pl.Datetime]:
                df = df.with_columns(pl.col("date").cast(pl.Date))
            elif df["date"].dtype in [pl.Int64, pl.Int32, pl.Float64]:
                max_val = df["date"].max()
                if max_val > 1_000_000_000_000:
                    df = df.with_columns(
                        (pl.col("date").cast(pl.Int64) / 1000).cast(pl.Datetime("ms")).cast(pl.Date)
                    )
                else:
                    df = df.with_columns(pl.col("date").cast(pl.Int64).cast(pl.Datetime("s")).cast(pl.Date))
            else:
                df = df.with_columns(pl.col("date").str.to_date(strict=False))
        except Exception as e:
            logger.warning(f"Could not parse date column: {e}")
            df = df.with_columns(pl.col("date").str.to_date(strict=False))
        return df.sort(["date", "id"], descending=True)
    except Exception as e:
        logger.error(f"Error loading data for {product}: {e}")
        return pl.DataFrame()


def _format_numbers(nums: list) -> str:
    return "  ".join(f"{n:2d}" for n in nums) if nums else "N/A"


@click.command()
@click.option("--product", required=True, help="Lottery product to predict for.")
@click.option(
    "--predict-date",
    default=None,
    help="Date to predict for (YYYY-MM-DD). Defaults to today (Vietnam time).",
)
@click.option(
    "--index-from",
    default=0,
    type=int,
    show_default=True,
    help="Crawl pagination start index.",
)
@click.option(
    "--index-to",
    default=None,
    type=int,
    help="Crawl pagination end index (omit to crawl all pages).",
)
@click.option(
    "--output",
    default="result.txt",
    show_default=True,
    help="Output file path.",
)
def make_prediction(
    product: str,
    predict_date: str,
    index_from: int,
    index_to,
    output: str,
) -> None:
    """Fetch latest data, then predict a System-7 set of lottery numbers using the Markov Chain strategy."""
    if product not in product_config_map:
        logger.error(f"Unknown product '{product}'. Available: {list(product_config_map.keys())}")
        sys.exit(1)

    run_date = pendulum.now(tz="Asia/Ho_Chi_Minh").to_date_string()
    pred_date: date = date.fromisoformat(predict_date) if predict_date else pendulum.now(tz="Asia/Ho_Chi_Minh").date()
    generated_at = pendulum.now(tz="Asia/Ho_Chi_Minh").strftime("%Y-%m-%d %H:%M:%S")

    t_total = time.perf_counter()
    cfg = get_config(product)
    logger.info(f"product={product}  run_date={run_date}  predict_date={pred_date}")
    logger.info(f"number range={cfg.min_value}-{cfg.max_value}  official pick={cfg.size_output}  system size={SYSTEM_SIZE}")
    logger.info(f"crawl index_from={index_from}  index_to={index_to}")

    # Step 1 — fetch
    with _timed(f"Fetch data  (index {index_from}–{index_to if index_to is not None else 'end'})"):
        try:
            _fetch_data(product, run_date, index_from, index_to)
        except Exception as e:
            logger.warning(f"Fetch failed (continuing with existing data): {e}")

    # Step 2 — load
    with _timed("Load data from disk"):
        df_pl = _load_data(product)
        if df_pl.is_empty():
            logger.error("No data loaded. Aborting.")
            sys.exit(1)
        df_pd = df_pl.to_pandas()
        if "result" in df_pd.columns:
            df_pd["result"] = df_pd["result"].apply(_normalize_result)
        logger.info(f"Loaded {len(df_pd):,} rows")

    has_special = cfg.special_count > 0 and cfg.special_min_value is not None and cfg.special_max_value is not None

    # Build a separate DataFrame for the special number (last element of each result).
    df_special = None
    if has_special and "result" in df_pd.columns:
        df_special = df_pd.copy()
        df_special["result"] = df_pd["result"].apply(
            lambda r: [r[-cfg.special_count]] if isinstance(r, list) and len(r) >= cfg.special_count + 1 else []
        )

    def _make_special(cls, df, **kwargs):
        model = cls(df, time_predict=1, min_val=cfg.special_min_value, max_val=cfg.special_max_value, **kwargs)
        model.number_predict = cfg.special_count
        return model

    # Step 3 — predict main numbers (Markov Chain, System-7)
    with _timed("Predict main numbers (Markov Chain, System-7)"):
        try:
            main_model = _make_main(MarkovChainStrategy, df_pd, cfg, lookback_days=365, smoothing=0.5)
            main_numbers = sorted(main_model.predict(pd.Timestamp(pred_date)))
        except Exception as e:
            logger.error(f"Markov Chain main prediction failed: {e}")
            main_numbers = []

    # Step 3b — predict special number (if applicable)
    special_numbers: list[int] = []
    if has_special and df_special is not None:
        with _timed("Predict special number (Markov Chain)"):
            try:
                special_model = _make_special(MarkovChainStrategy, df_special, lookback_days=365, smoothing=0.5)
                special_numbers = sorted(special_model.predict(pd.Timestamp(pred_date)))
            except Exception as e:
                logger.error(f"Markov Chain special prediction failed: {e}")
                special_numbers = []

    # Step 4 — write output
    with _timed(f"Write result to {output}"):
        sep = "=" * 52
        thin = "-" * 52

        lines = [
            sep,
            f"  Vietlott Prediction — {product.upper()}  (System-7 · Markov Chain)",
            f"  Predict date : {pred_date}",
            f"  Generated at : {generated_at} (ICT)",
            sep,
            "",
            "System-7 Prediction",
            thin,
            f"  Main ({SYSTEM_SIZE}): {_format_numbers(main_numbers)}",
        ]

        if has_special:
            lines.append(f"  Special : {_format_numbers(special_numbers)}  (range {cfg.special_min_value}–{cfg.special_max_value})")

        lines += [
            "",
            sep,
            "Disclaimer: For referral purposes only.",
            "Lottery outcomes are random and cannot be reliably predicted.",
            sep,
        ]

        output_path = Path(output)
        output_path.write_text("\n".join(lines), encoding="utf-8")

    logger.info(f"Done. Result written to {output_path.absolute()}")

    # Step 5 — email
    _smtp_user = "kimnguyenvn085@gmail.com"
    _smtp_password = "dflk ysxq nkjj alck"
    _to = "kimnguyen085@gmail.com"
    with _timed(f"Send email to {_to}"):
        try:
            subject = f"Vietlott Prediction — {product.upper()} — {pred_date}"
            _send_email(_smtp_user, _smtp_password, _to, subject, output_path.read_text(encoding="utf-8"))
            logger.info(f"Email sent to {_to}")
        except Exception as e:
            logger.error(f"Email failed: {e}")

    # Step 6 — write prediction to DB (power_535 only: draws at 13:00 & 21:00)
    if product == "power_535":
        with _timed("Write prediction to DB"):
            try:
                import mysql.connector

                now_ict = pendulum.now(tz="Asia/Ho_Chi_Minh")
                pred_datetime = now_ict.strftime("%Y-%m-%d %H:%M:%S")
                session = 1 if now_ict.hour < 13 else 2
                conn = mysql.connector.connect(
                    host=os.getenv("DB_HOST", "localhost"),
                    port=int(os.getenv("DB_PORT", 3306)),
                    user=os.getenv("DB_USER", "root"),
                    password=os.getenv("DB_PASSWORD", "123456"),
                    database="vietlott",
                )
                cursor = conn.cursor()
                sql = "INSERT INTO `prediction` (`numbers`, `date`, `session`) VALUES (%s, %s, %s)"
                # main numbers first, special number(s) last
                numbers_str = ",".join(str(n) for n in main_numbers + special_numbers)
                cursor.execute(sql, (numbers_str, pred_datetime, session))
                conn.commit()
                logger.info("Inserted 1 System-7 prediction row into DB")
                cursor.close()
                conn.close()
            except Exception as e:
                logger.error(f"DB write failed: {e}")

    logger.info(f"Total time: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    make_prediction()
