from ultralytics import YOLO


model = YOLO("yolov8n.pt")


def detect_faces(frame):

    results = model(frame)

    faces = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            # COCO class 0 = person
            if class_id == 0:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                # append takes ONE object, so use a tuple
                faces.append(
                    (x1, y1, x2, y2)
                )

    return faces