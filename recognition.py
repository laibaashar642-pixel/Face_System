import cv2
import numpy as np
from datetime import datetime

from face.detector import detect_faces
from face.embedding import get_embedding

from database.db import (
    get_all_students_with_embeddings,
    embedding_from_bytes,
    save_attendance,
    already_marked_today
)

MATCH_THRESHOLD = 0.70


def cosine_similarity(embedding1, embedding2):

    embedding1 = np.asarray(
        embedding1,
        dtype=np.float32
    )

    embedding2 = np.asarray(
        embedding2,
        dtype=np.float32
    )

    dot_product = np.dot(
        embedding1,
        embedding2
    )

    norm1 = np.linalg.norm(
        embedding1
    )

    norm2 = np.linalg.norm(
        embedding2
    )

    if norm1 == 0 or norm2 == 0:
        return 0.0

    similarity = dot_product / (
        norm1 * norm2
    )

    return float(similarity)


def find_best_match(current_embedding):

    students = (
        get_all_students_with_embeddings()
    )

    if not students:
        return None, 0.0

    best_student = None
    best_score = -1.0

    for student in students:

        stored_embedding = (
            embedding_from_bytes(
                student["face_embedding"]
            )
        )

        score = cosine_similarity(
            current_embedding,
            stored_embedding
        )

        print(
            student["name"],
            "Similarity:",
            round(score, 4)
        )

        if score > best_score:

            best_score = score
            best_student = student

    return best_student, best_score


def recognize_from_camera():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Camera Not Opened!")
        return

    print("Camera Started!")
    print("Press SPACE to scan face")
    print("Press Q to exit")


    while True:

        success, frame = camera.read()

        if not success:

            print("Frame Not Reading!")
            break


        faces = detect_faces(frame)


        for (x1, y1, x2, y2) in faces:

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Detected",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


        cv2.imshow(
            "Face Attendance Scanner",
            frame
        )


        key = cv2.waitKey(1) & 0xFF


        if key == ord("q"):

            print("Attendance Scanner Stopped!")
            break


        if key == 32:

            if len(faces) == 0:

                print("No Person Detected!")
                continue


            try:

                print(
                    "\nScanning..."
                )


                # Take first detected area
                x1, y1, x2, y2 = faces[0]


                # Crop detected area
                cropped_face = frame[
                    y1:y2,
                    x1:x2
                ]


                # Generate embedding
                current_embedding = get_embedding(
                    cropped_face
                )


                student, score = find_best_match(
                    current_embedding
                )


                print(
                    "Best Similarity:",
                    round(score, 4)
                )


                if (
                    student is not None
                    and score >= MATCH_THRESHOLD
                ):

                    print("\nMATCH FOUND!")

                    print(
                        "Name:",
                        student["name"]
                    )

                    print(
                        "Roll Number:",
                        student["roll_number"]
                    )


                    # Current date and time
                    now = datetime.now()

                    date = now.strftime(
                        "%Y-%m-%d"
                    )

                    time = now.strftime(
                        "%H:%M:%S"
                    )


                    # Check if already marked
                    if already_marked_today(
                        student["id"],
                        date
                    ):

                        print(
                            "Attendance Already Marked Today!"
                        )

                    else:

                        save_attendance(
                            student["id"],
                            date,
                            time,
                            "Present"
                        )

                        print(
                            "Attendance Marked Successfully!"
                        )

                else:

                    print(
                        "\nUNKNOWN PERSON!"
                    )


            except Exception as e:

                print(
                    "Recognition Failed!"
                )

                print(e)


    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    recognize_from_camera()