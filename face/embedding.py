import numpy as np
#Deepface is a framework which actually helps to provide or helps to access the different face recognition models
from deepface import DeepFace


def get_embedding(image):

    result = DeepFace.represent(
        img_path=image,
        model_name="Facenet",
        enforce_detection=True
    )
#Converting the numpy into the embedding 

    embedding = np.array(
        result[0]["embedding"],
        dtype=np.float32
    )

    return embedding