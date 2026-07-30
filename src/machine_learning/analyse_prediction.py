#!/usr/bin/env python
"""
Fetch power_535 results, sync to DB, then analyse predictions against results to record prizes.

Usage:
    python analyse_prediction.py
    python analyse_prediction.py --skip-fetch
"""

import os
import sys

import click
import pendulum
import polars as pl
from loguru import logger

from vietlott.config.map_class import map_class_name
from vietlott.config.products import get_config

PRODUCT = "power_535"
_MAIN_COUNT = 5
_SPECIAL_IDX = 5  # result list: [main×5, special×1]


def _db_conn():
    import mysql.connector

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", "123456"),
        database="vietlott",
    )


def _sync_results(conn, rows: list[dict]) -> list[tuple[int, str, str, int]]:
    """Insert result rows that don't yet exist.

    Rows are sorted by (date, source id) so the first result per day = session 1
    (13:00 draw) and the second = session 2 (21:00 draw). Session is persisted to DB.

    Returns list of (result_id, date_str, numbers_str, session).
    """
    from collections import defaultdict

    cursor = conn.cursor()
    synced: list[tuple[int, str, str, int]] = []
    inserted = 0
    date_counter: dict[str, int] = defaultdict(int)

    sorted_rows = sorted(rows, key=lambda r: (str(r.get("date", "")), str(r.get("id", ""))))

    for row in sorted_rows:
        nums = row.get("result", [])
        if not isinstance(nums, list) or len(nums) < _MAIN_COUNT + 1:
            continue
        numbers_str = ",".join(str(n) for n in nums)
        date_str = str(row["date"])[:10]

        date_counter[date_str] += 1
        session = date_counter[date_str]  # 1 = 13:00 draw, 2 = 21:00 draw

        cursor.execute(
            "SELECT id FROM `result` WHERE `date` = %s AND `numbers` = %s",
            (date_str, numbers_str),
        )
        existing = cursor.fetchone()
        if existing:
            synced.append((existing[0], date_str, numbers_str, session))
        else:
            cursor.execute(
                "INSERT INTO `result` (`numbers`, `date`, `session`) VALUES (%s, %s, %s)",
                (numbers_str, date_str, session),
            )
            synced.append((cursor.lastrowid, date_str, numbers_str, session))
            inserted += 1

    conn.commit()
    cursor.close()
    logger.info(f"Results synced: {inserted} inserted, {len(synced) - inserted} already existed")
    return synced


def _determine_prize(
    pred_main: set[int],
    pred_special: int,
    act_main: set[int],
    act_special: int,
) -> tuple[int, int] | None:
    """Return (rank, amount) for the highest matching prize, or None."""
    m = len(pred_main & act_main)
    s = pred_special == act_special
    if m == 5 and s:  return (0, 99_999_999_999)   # Premium
    if m == 5:        return (1, 10_000_000)         # 1st
    if m == 4 and s:  return (2, 5_000_000)          # 2nd
    if m == 4:        return (3, 500_000)             # 3rd
    if m == 3 and s:  return (4, 100_000)             # 4th
    if m == 3:        return (5, 30_000)              # 5th
    if s:             return (6, 10_000)              # 6th
    return None


@click.command()
@click.option("--skip-fetch", is_flag=True, default=False, help="Skip fetching latest data.")
def analyse_prediction(skip_fetch: bool) -> None:
    """Sync power_535 results to DB, then evaluate all predictions for prizes."""
    run_date = pendulum.now(tz="Asia/Ho_Chi_Minh").to_date_string()
    cfg = get_config(PRODUCT)

    # Step 1 — fetch latest results
    if not skip_fetch:
        logger.info("Fetching latest power_535 data...")
        try:
            product_obj = map_class_name[PRODUCT]()
            product_obj.crawl(run_date_str=run_date, index_from=0, index_to=None)
        except Exception as e:
            logger.warning(f"Fetch failed (continuing with existing data): {e}")
    else:
        logger.info("Skipping fetch (--skip-fetch)")

    # Step 2 — load JSONL
    logger.info(f"Loading {cfg.raw_path}")
    try:
        rows = pl.read_ndjson(cfg.raw_path).to_dicts()
    except Exception as e:
        logger.error(f"Failed to load JSONL: {e}")
        sys.exit(1)
    logger.info(f"Loaded {len(rows):,} records from JSONL")

    # Step 3 — connect and sync results to DB
    try:
        conn = _db_conn()
    except Exception as e:
        logger.error(f"DB connection failed: {e}")
        sys.exit(1)

    all_results = _sync_results(conn, rows)

    # Step 4 — load all predictions from DB
    cursor = conn.cursor()
    cursor.execute("SELECT id, numbers, DATE(`date`), `session` FROM `prediction`")
    predictions = cursor.fetchall()
    logger.info(f"Found {len(predictions)} predictions in DB")

    # Step 5 — compare each prediction against results with matching date and session
    won_count = 0
    won_ids: list[int] = []
    for pred_id, pred_numbers_str, pred_date, pred_session in predictions:
        pred_nums = [int(n) for n in pred_numbers_str.split(",")]
        if len(pred_nums) < _MAIN_COUNT + 1:
            logger.warning(f"Prediction {pred_id} has unexpected format: {pred_numbers_str!r}")
            continue

        pred_main = set(pred_nums[:_MAIN_COUNT])
        pred_special = pred_nums[_SPECIAL_IDX]
        pred_date_str = str(pred_date)[:10]

        for result_id, result_date_str, result_numbers_str, result_session in all_results:
            if result_date_str != pred_date_str or result_session != pred_session:
                continue

            act_nums = [int(n) for n in result_numbers_str.split(",")]
            act_main = set(act_nums[:_MAIN_COUNT])
            act_special = act_nums[_SPECIAL_IDX]

            prize = _determine_prize(pred_main, pred_special, act_main, act_special)
            if prize is None:
                continue

            rank, amount = prize

            cursor.execute(
                "SELECT id, `rank` FROM `won` WHERE `result_id` = %s AND `prediction_id` = %s",
                (result_id, pred_id),
            )
            existing = cursor.fetchone()
            if existing:
                existing_id, existing_rank = existing
                if rank < existing_rank:  # lower rank number = higher prize
                    cursor.execute(
                        "UPDATE `won` SET `rank` = %s, `amount` = %s WHERE `id` = %s",
                        (rank, amount, existing_id),
                    )
                    won_ids.append(existing_id)
                else:
                    continue
            else:
                cursor.execute(
                    "INSERT INTO `won` (`result_id`, `prediction_id`, `rank`, `amount`) VALUES (%s, %s, %s, %s)",
                    (result_id, pred_id, rank, amount),
                )
                won_ids.append(cursor.lastrowid)
            logger.info(
                f"Prize won — pred={pred_id}  result={result_id}  date={result_date_str}"
                f"  rank={'Premium' if rank == 0 else rank}  amount={amount:,}"
            )
            won_count += 1

    conn.commit()

    # Step 6 — email prizes found in this run
    if won_count > 0:
        placeholders = ",".join(["%s"] * len(won_ids))
        cursor.execute(
            f"""
            SELECT w.id, w.rank, w.amount, r.numbers, r.date, p.numbers
            FROM `won` w
            JOIN `result` r ON r.id = w.result_id
            JOIN `prediction` p ON p.id = w.prediction_id
            WHERE w.id IN ({placeholders})
            ORDER BY w.rank ASC
            """,
            won_ids,
        )
        won_rows = cursor.fetchall()

        lines = [
            f"Vietlott Power 5/35 — Prize Alert — {run_date}",
            "=" * 52,
            "",
        ]
        for won_id, rank, amount, result_numbers, result_date, pred_numbers in won_rows:
            prize_label = "Premium" if rank == 0 else f"#{rank}"
            lines += [
                f"  Prize     : {prize_label}",
                f"  Amount    : {amount:,} VND",
                f"  Result    : {result_numbers}",
                f"  Prediction: {pred_numbers}",
                f"  Draw date : {result_date}",
                "",
            ]
        lines += [
            "=" * 52,
            "Disclaimer: For referral purposes only.",
        ]
        body = "\n".join(lines)

        _smtp_user = "kimnguyenvn085@gmail.com"
        _smtp_password = "dflk ysxq nkjj alck"
        _to = "kimnguyen085@gmail.com"
        subject = f"Vietlott Prize Alert — POWER 5/35 — {run_date}"
        try:
            from email.mime.multipart import MIMEMultipart
            from email.mime.text import MIMEText
            import smtplib

            msg = MIMEMultipart()
            msg["From"] = _smtp_user
            msg["To"] = _to
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain", "utf-8"))
            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls()
                server.login(_smtp_user, _smtp_password)
                server.sendmail(_smtp_user, _to, msg.as_string())
            logger.info(f"Prize alert email sent to {_to}")
        except Exception as e:
            logger.error(f"Email failed: {e}")

    cursor.close()
    conn.close()
    logger.info(f"Analysis complete. {won_count} new prize(s) recorded.")


if __name__ == "__main__":
    analyse_prediction()
