import numpy as np
import sqlite3

from pathlib import Path
from datetime import datetime

import cv2


BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "attendance.db"


def get_connection():

    connection = sqlite3.connect(
        DB_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection


def init_db():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            face_embedding BLOB NOT NULL,
            face_image BLOB,
            created_at TEXT NOT NULL
        )
        """
    )

    # Add face_image column for old databases
    try:

        cursor.execute(
            """
            ALTER TABLE students
            ADD COLUMN face_image BLOB
            """
        )

    except sqlite3.OperationalError:

        pass

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL,

            FOREIGN KEY (student_id)
            REFERENCES students(id)
        )
        """
    )

    connection.commit()

    connection.close()



def add_student(
    name,
    roll_number,
    face_embedding,
    face_image
):

    connection = get_connection()

    cursor = connection.cursor()

    created_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    embedding_array = np.asarray(
        face_embedding,
        dtype=np.float32
    )

    embedding_bytes = embedding_array.tobytes()

    success, image_encoded = cv2.imencode(
        ".jpg",
        face_image
    )

    if not success:

        connection.close()

        raise ValueError(
            "Face image could not be encoded"
        )

    image_bytes = image_encoded.tobytes()

    cursor.execute(
        """
        INSERT INTO students
        (
            name,
            roll_number,
            face_embedding,
            face_image,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            name,
            roll_number,
            embedding_bytes,
            image_bytes,
            created_at
        )
    )

    connection.commit()

    student_id = cursor.lastrowid

    connection.close()

    return student_id


def embedding_from_bytes(data):

    return np.frombuffer(
        data,
        dtype=np.float32
    )


def get_student_by_roll(
    roll_number
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM students
        WHERE roll_number = ?
        """,
        (
            roll_number,
        )
    )

    student = cursor.fetchone()

    connection.close()

    return student

def get_all_students_with_embeddings():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            id,
            name,
            roll_number,
            face_embedding,
            created_at
        FROM students
        ORDER BY id DESC
        """
    )

    students = cursor.fetchall()

    connection.close()

    return students


def save_attendance(
    student_id,
    date,
    time,
    status
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO attendance
        (
            student_id,
            date,
            time,
            status
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            student_id,
            date,
            time,
            status
        )
    )

    connection.commit()

    attendance_id = cursor.lastrowid

    connection.close()

    return attendance_id

def already_marked_today(
    student_id,
    date
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT id
        FROM attendance
        WHERE student_id = ?
        AND date = ?
        AND status = 'Present'
        """,
        (
            student_id,
            date
        )
    )

    record = cursor.fetchone()

    connection.close()

    return record is not None


def get_today_attendance(
    date
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            attendance.id,
            students.name,
            students.roll_number,
            attendance.date,
            attendance.time,
            attendance.status

        FROM attendance

        LEFT JOIN students
        ON attendance.student_id = students.id

        WHERE attendance.date = ?

        ORDER BY attendance.time DESC
        """,
        (
            date,
        )
    )

    records = cursor.fetchall()

    connection.close()

    return records



if __name__ == "__main__":

    init_db()

    print(
        "Database Initialized Successfully!"
    )

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        """
    )

    tables = cursor.fetchall()

    for table in tables:

        print(
            table["name"]
        )

    connection.close()