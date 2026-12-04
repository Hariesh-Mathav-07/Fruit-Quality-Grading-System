
from datetime import datetime
from pathlib import Path

import mysql.connector


BASE_DIR = Path(__file__).resolve().parent

DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "hari123",
    "database": "fruit_grading_db"
}

GRADE_MAPPING = {
    "Good": "Grade A",
    "Mixed": "Grade B",
    "Bad": "Grade C",
    "Grade A": "Grade A",
    "Grade B": "Grade B",
    "Grade C": "Grade C"
}


def get_connection():
    return mysql.connector.connect(**DB_CONFIG)


def create_table():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            timestamp DATETIME NOT NULL,
            image_path VARCHAR(500) NOT NULL,
            efficientnet_fruit VARCHAR(50),
            efficientnet_quality VARCHAR(50),
            efficientnet_confidence FLOAT,
            mobilenet_fruit VARCHAR(50),
            mobilenet_quality VARCHAR(50),
            mobilenet_confidence FLOAT,
            resnet_fruit VARCHAR(50),
            resnet_quality VARCHAR(50),
            resnet_confidence FLOAT
        )
    """)

    connection.commit()
    cursor.close()
    connection.close()


def map_quality(quality):
    return GRADE_MAPPING.get(quality, quality)


def save_prediction(image_path, results):
    efficientnet = results["EfficientNetB0"]
    mobilenet = results["MobileNetV2"]
    resnet = results["ResNet50"]

    efficientnet_quality = map_quality(efficientnet["quality"])
    mobilenet_quality = map_quality(mobilenet["quality"])
    resnet_quality = map_quality(resnet["quality"])

    connection = get_connection()
    cursor = connection.cursor()

    query = """
        INSERT INTO predictions (
            timestamp,
            image_path,
            efficientnet_fruit,
            efficientnet_quality,
            efficientnet_confidence,
            mobilenet_fruit,
            mobilenet_quality,
            mobilenet_confidence,
            resnet_fruit,
            resnet_quality,
            resnet_confidence
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    values = (
        datetime.now(),
        str(image_path),
        efficientnet["fruit"],
        efficientnet_quality,
        efficientnet["confidence"],
        mobilenet["fruit"],
        mobilenet_quality,
        mobilenet["confidence"],
        resnet["fruit"],
        resnet_quality,
        resnet["confidence"]
    )

    try:
        cursor.execute(query, values)
        connection.commit()
    finally:
        cursor.close()
        connection.close()


def get_prediction_history():
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT *
            FROM predictions
            ORDER BY timestamp DESC
        """)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()