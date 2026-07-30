import mysql.connector
import os
import sys

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", 3306))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "123456")
DB_NAME = "vietlott"

DDL = [
    f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;",
    f"USE `{DB_NAME}`;",
    """
    CREATE TABLE IF NOT EXISTS `result` (
        `id`      INT          NOT NULL AUTO_INCREMENT,
        `numbers` VARCHAR(255) NOT NULL,
        `date`    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
        `session` TINYINT      NOT NULL DEFAULT 1,
        PRIMARY KEY (`id`)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
    """
    CREATE TABLE IF NOT EXISTS `prediction` (
        `id`      INT          NOT NULL AUTO_INCREMENT,
        `numbers` VARCHAR(255) NOT NULL,
        `date`    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
        `session` TINYINT      NOT NULL DEFAULT 1,
        PRIMARY KEY (`id`)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
    """
    CREATE TABLE IF NOT EXISTS `won` (
        `id`            INT NOT NULL AUTO_INCREMENT,
        `result_id`     INT NOT NULL,
        `prediction_id` INT NOT NULL,
        `rank`          INT NOT NULL,
        `amount`        BIGINT NOT NULL,
        PRIMARY KEY (`id`),
        CONSTRAINT `fk_won_result`     FOREIGN KEY (`result_id`)     REFERENCES `result`     (`id`) ON DELETE CASCADE,
        CONSTRAINT `fk_won_prediction` FOREIGN KEY (`prediction_id`) REFERENCES `prediction` (`id`) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
]


def main():
    try:
        conn = mysql.connector.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
        )
    except mysql.connector.Error as e:
        print(f"Connection failed: {e}")
        sys.exit(1)

    cursor = conn.cursor()
    for statement in DDL:
        stmt = statement.strip()
        if not stmt:
            continue
        cursor.execute(stmt)
        print(f"OK: {stmt[:80].replace(chr(10), ' ')}{'...' if len(stmt) > 80 else ''}")

    conn.commit()
    cursor.close()
    conn.close()
    print(f"\nDatabase '{DB_NAME}' initialized successfully.")


if __name__ == "__main__":
    main()
