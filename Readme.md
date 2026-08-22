Bilkul yr — **professional README**, concise, clean, aur sirf important places par symbols use karte hain. Tumhare project ke liye ye ready-to-paste `README.md` hai:

````markdown
# Face Attendance System

A smart **Face Recognition-Based Attendance System** built using Python, YOLO, DeepFace, OpenCV, and SQLite.

The system automatically detects a person through a camera, generates facial embeddings, compares them with registered students, and marks attendance for recognized students.

---

## Key Features

- Face detection using YOLO
- Face recognition using DeepFace embeddings
- SQLite database integration
- Student enrollment with facial data
- Real-time face scanning
- Automatic attendance marking
- Unknown person detection
- Duplicate attendance prevention
- Stores attendance date and time
- Facial embeddings stored efficiently as binary data

---

## System Architecture

```text
                ┌──────────────────┐
                │      Camera      │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │   YOLO Detection │
                │ Detects Person   │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ Face Processing  │
                │  & Face Region   │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ DeepFace Model   │
                │ Generate Vector  │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ Similarity Check │
                │ Cosine Similarity│
                └────────┬─────────┘
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
     ┌────────────────┐    ┌────────────────┐
     │ Known Student  │    │ Unknown Person │
     └───────┬────────┘    └────────────────┘
             │
             ▼
     ┌────────────────┐
     │ SQLite Database│
     │ Mark Attendance│
     └────────────────┘
````

---

## Project Workflow

### 1. Student Enrollment

The camera opens during enrollment.

The system:

1. Detects the person using YOLO.
2. Extracts the required face/person region.
3. Generates a facial embedding using DeepFace.
4. Stores the student's information and embedding in SQLite.

```text
Camera → YOLO Detection → DeepFace Embedding → SQLite Database
```

---

### 2. Face Recognition

During attendance, the camera continuously scans the person.

The system:

```text
Live Camera
     ↓
YOLO Detection
     ↓
Face Embedding
     ↓
Compare with Stored Embeddings
     ↓
Cosine Similarity
     ↓
Known / Unknown
```

If the similarity score is greater than the defined threshold, the student is recognized.

---

### 3. Attendance Marking

Once a student is recognized:

```text
Student Identified
        ↓
Check Today's Attendance
        ↓
Already Marked?
   ↙           ↘
 Yes            No
  ↓              ↓
Skip       Save Attendance
                ↓
          SQLite Database
```

This prevents duplicate attendance records for the same student on the same day.

---

## Database Structure

### Students Table

Stores registered student information.

| Column         | Description                     |
| -------------- | ------------------------------- |
| id             | Unique student ID               |
| name           | Student name                    |
| roll_number    | Unique roll number              |
| face_embedding | Facial embedding stored as BLOB |
| created_at     | Registration date and time      |

### Attendance Table

Stores attendance records.

| Column     | Description          |
| ---------- | -------------------- |
| id         | Attendance ID        |
| student_id | Reference to student |
| date       | Attendance date      |
| time       | Attendance time      |
| status     | Present status       |

---

## Technologies Used

* Python
* OpenCV
* YOLOv8
* DeepFace
* TensorFlow
* NumPy
* SQLite

---

## Project Structure

```text
Face_System/
│
├── database/
│   └── db.py
│
├── face/
│   ├── detector.py
│   ├── embedding.py
│   └── recognition.py
│
├── enrollment.py
├── attendance_service.py
├── camera_test.py
├── attendance.db
├── requirements.txt
└── README.md
```

---

## How to Run

### Clone the repository

```bash
git clone <your-repository-url>
cd Face_System
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Initialize the database

```bash
cd database
python db.py
```

### Enroll a student

```bash
python enrollment.py
```

### Start face recognition

```bash
python recognition.py
```

---

## Recognition Logic

The system uses **Cosine Similarity** to compare:

```text
Current Face Embedding
          vs
Stored Student Embeddings
```

If:

```text
Similarity Score ≥ Threshold
```

The student is recognized.

Otherwise:

```text
UNKNOWN PERSON
```

---

## Future Improvements

* Dedicated face-trained YOLO model instead of general person detection
* Store captured enrollment image in SQLite
* Streamlit dashboard
* Attendance history and reports
* Export attendance to CSV or Excel
* Cloud database integration
* Multi-camera support
* Web-based deployment

---

## Author

**Laiba Ashar**

> Turning computer vision into real-world automation.

```


