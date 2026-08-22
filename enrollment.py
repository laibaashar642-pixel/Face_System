import cv2

from face.detector import detect_faces
from face.embedding import get_embedding

from database.db import (
    init_db,
    add_student,
    get_student_by_roll
)


def enroll_student(name, roll_number):

    existing_student = get_student_by_roll(
        roll_number
    )

    if existing_student:

        print("Student Already Exists!")
        return


    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Camera Not Opened!")
        return


    print("\nCamera Started!")
    print("Position yourself in front of the camera")
    print("Press SPACE to capture")
    print("Press Q to cancel")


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
            "Student Enrollment",
            frame
        )


        key = cv2.waitKey(1) & 0xFF


        if key == ord("q"):

            print("Enrollment Cancelled!")
            break


        if key == 32:

            if len(faces) == 0:

                print("No Person Detected!")
                continue


            try:

                # Take first detected area
                x1, y1, x2, y2 = faces[0]


                # Crop detected area
                cropped_face = frame[
                    y1:y2,
                    x1:x2
                ]


                print(
                    "Generating Face Embedding..."
                )


                embedding = get_embedding(
                    cropped_face
                )


                student_id = add_student(
                    name,
                    roll_number,
                    embedding,
                    cropped_face
                )


                print(
                    "\nStudent Enrolled Successfully!"
                )

                print(
                    "Student ID:",
                    student_id
                )

                print(
                    "Name:",
                    name
                )

                print(
                    "Roll Number:",
                    roll_number
                )

                break


            except Exception as e:

                print("Enrollment Failed!")
                print(e)


    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    init_db()

    name = input(
        "Enter Student Name: "
    )

    roll_number = input(
        "Enter Roll Number: "
    )

    enroll_student(
        name,
        roll_number
    )