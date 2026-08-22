import streamlit as st
import numpy as np
import cv2

from datetime import datetime

from database.db import (
    init_db,
    add_student,
    get_student_by_roll,
    get_all_students_with_embeddings,
    embedding_from_bytes,
    save_attendance,
    already_marked_today,
    get_today_attendance
)

from face.detector import detect_faces
from face.embedding import get_embedding


MATCH_THRESHOLD = 0.70


init_db()

def cosine_similarity(embedding1, embedding2):

    embedding1 = np.array(
        embedding1,
        dtype=np.float32
    )

    embedding2 = np.array(
        embedding2,
        dtype=np.float32
    )

    dot_product = np.dot(
        embedding1,
        embedding2
    )

    norm1 = np.linalg.norm(embedding1)

    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:

        return 0.0

    return float(
        dot_product / (
            norm1 * norm2
        )
    )



def find_best_match(current_embedding):

    students = get_all_students_with_embeddings()

    if not students:

        return None, 0.0

    best_student = None

    best_score = -1.0

    for student in students:

        stored_embedding = embedding_from_bytes(
            student["face_embedding"]
        )

        score = cosine_similarity(
            current_embedding,
            stored_embedding
        )

        if score > best_score:

            best_score = score

            best_student = student

    return best_student, best_score



st.set_page_config(
    page_title="Face Attendance System",
    page_icon="📸"
)

st.title("📸 Face Attendance System")


page = st.sidebar.selectbox(
    "Choose Option",
    [
        "Enroll Student",
        "Mark Attendance",
        "View Attendance"
    ]
)


if page == "Enroll Student":

    st.header(
        "📝 Enroll New Student"
    )

    name = st.text_input(
        "Enter Student Name"
    )

    roll_number = st.text_input(
        "Enter Roll Number"
    )

    # Camera only for one-time capture
    image_file = st.camera_input(
        "Capture Student Face"
    )

    if st.button(
        "Enroll Student"
    ):

        if not name or not roll_number:

            st.error(
                "Please enter Name and Roll Number!"
            )

        elif image_file is None:

            st.error(
                "Please capture a face!"
            )

        else:

            existing_student = get_student_by_roll(
                roll_number
            )

            if existing_student:

                st.warning(
                    "Student already exists!"
                )

            else:

                file_bytes = np.asarray(
                    bytearray(
                        image_file.read()
                    ),
                    dtype=np.uint8
                )

                frame = cv2.imdecode(
                    file_bytes,
                    cv2.IMREAD_COLOR
                )

                if frame is None:

                    st.error(
                        "Could not read captured image!"
                    )

                else:

                    faces = detect_faces(
                        frame
                    )

                    if len(faces) == 0:

                        st.error(
                            "No face detected!"
                        )

                    elif len(faces) > 1:

                        st.error(
                            "Multiple faces detected! "
                            "Please capture only one person."
                        )

                    else:

                        with st.spinner(
                            "Generating Face Embedding..."
                        ):

                            embedding = np.array(
                                get_embedding(
                                    frame
                                ),
                                dtype=np.float32
                            )

                        student_id = add_student(
                            name,
                            roll_number,
                            embedding,
                            frame
                        )

                        st.success(
                            "Student Enrolled Successfully!"
                        )

                        st.write(
                            "Student ID:",
                            student_id
                        )


elif page == "Mark Attendance":

    st.header(
        "📸 Live Attendance Scanner"
    )

    st.info(
        "Click Start Scanner. "
        "The camera will continuously scan your face."
    )


    # Session state
    if "scanner_running" not in st.session_state:

        st.session_state.scanner_running = False


    col1, col2 = st.columns(2)


    with col1:

        start_button = st.button(
            "▶ Start Scanner"
        )


    with col2:

        stop_button = st.button(
            "⏹ Stop Scanner"
        )


    if start_button:

        st.session_state.scanner_running = True


    if stop_button:

        st.session_state.scanner_running = False


    camera_placeholder = st.empty()

    status_placeholder = st.empty()


    if st.session_state.scanner_running:

        cap = cv2.VideoCapture(
            0
        )

        if not cap.isOpened():

            st.error(
                "Could not open camera!"
            )

            st.session_state.scanner_running = False

        else:

            status_placeholder.info(
                "🔍 Scanner is running..."
            )


            frame_count = 0


            while (
                st.session_state.scanner_running
            ):

                success, frame = cap.read()


                if not success:

                    status_placeholder.error(
                        "Could not read camera!"
                    )

                    break


               
                display_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                camera_placeholder.image(
                    display_frame,
                    channels="RGB",
                    use_container_width=True
                )


                frame_count += 1


                if frame_count % 10 != 0:

                    continue


                faces = detect_faces(
                    frame
                )


                if len(faces) == 0:

                    continue


                # Only one person should be scanned
                if len(faces) > 1:

                    status_placeholder.warning(
                        "Multiple faces detected! "
                        "Please keep only one person."
                    )

                    continue


                try:

                   
                    current_embedding = np.array(
                        get_embedding(
                            frame
                        ),
                        dtype=np.float32
                    )


                 
                    student, score = find_best_match(
                        current_embedding
                    )


                   
                    if (
                        student is not None
                        and score >= MATCH_THRESHOLD
                    ):

                        current_date = datetime.now().strftime(
                            "%Y-%m-%d"
                        )

                        current_time = datetime.now().strftime(
                            "%H:%M:%S"
                        )


                        # Check duplicate attendance
                        if already_marked_today(
                            student["id"],
                            current_date
                        ):

                            status_placeholder.warning(
                                f"⚠️ {student['name']} "
                                "attendance is already marked today!"
                            )

                        else:

                            save_attendance(
                                student["id"],
                                current_date,
                                current_time,
                                "Present"
                            )

                            status_placeholder.success(
                                f"✅ Attendance Marked!\n\n"
                                f"Name: {student['name']}\n\n"
                                f"Roll Number: "
                                f"{student['roll_number']}\n\n"
                                f"Similarity Score: "
                                f"{round(score, 4)}"
                            )


                        # Stop scanner after successful match
                        st.session_state.scanner_running = False

                        break

                    else:

                        status_placeholder.info(
                            f"Scanning... "
                            f"Similarity: "
                            f"{round(score, 4)}"
                        )


                except Exception as e:

                    status_placeholder.warning(
                        f"Scanning error: {str(e)}"
                    )


            cap.release()

            st.session_state.scanner_running = False

            print(
                "Attendance Scanner Stopped!"
            )


elif page == "View Attendance":

    st.header(
        "📋 Today's Attendance"
    )


    current_date = datetime.now().strftime(
        "%Y-%m-%d"
    )


    records = get_today_attendance(
        current_date
    )


    if records:

        data = []


        for record in records:

            data.append(
                {
                    "Name": record["name"],
                    "Roll Number": record[
                        "roll_number"
                    ],
                    "Date": record["date"],
                    "Time": record["time"],
                    "Status": record["status"]
                }
            )


        st.dataframe(
            data,
            use_container_width=True
        )


    else:

        st.info(
            "No attendance records for today."
        )