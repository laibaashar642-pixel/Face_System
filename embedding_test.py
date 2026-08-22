import cv2
from face.embedding import get_embedding
def main():
    camera=cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Camera Not Opened!")
        return
    print("Camera Started!")
    print("Press Space to Capture the face!")
    print("Press Q to exist")
    while True:
        success,frame=camera.read()
        if not success:
            print("Frame Not Reading!")
            break
        cv2.imshow("Embedding Test",frame)
        key=cv2.waitKey(1)& 0xFF
        if key==ord("q"):
            break
        if key==32:
            try:
                embedding=get_embedding(frame)
                print("\n Embeddings Generated!")
                print("\n Embeddings Length:",len(embedding))
                print("\n First 5 values:",embedding[:5])
            except Exception as e:
                print("Face Embedding Failed:")
                print(e)
    camera.release()
    cv2.destroyAllWindows()
if __name__=="__main__":
 main()
