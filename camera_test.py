import cv2
from face.detector import detect_faces


def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Camera Not Opened!")
        return

    print("Camera Started!")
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
                "Person Detected",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "YOLO Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()