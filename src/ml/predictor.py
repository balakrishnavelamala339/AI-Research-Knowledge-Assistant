import os 
import pickle

import numpy as np
import tensorflow as tf

from config.settings import settings 

class DocumentClassifier:
    def __init__(self):
        self._model=None
        self._label_encoder=None
        self._categories=None

    def _ensure_loaded(self):
        if self._model is not None:
            return 
        if not os.path.exists(settings.model_path):
            raise FileNotFoundError(
                f"No trained model found at{settings.model_path}."
                "Run `python -m src.ml.train_classifier` first."
            )
        self._model=tf.keras.models.load_model(settings.model_path)
        with open(settings.tokenizer_path,"rb") as f:
            artifact = pickle.load(f)
        self._label_encoder=artifact['label_encoder']
        self._categories =artifact["categories"]
    
    def predict(self,text:str)->dict:
        self._ensure_loaded()
        sample=text[:2000] if text else ""
        probs =self._model.predict(np.array([sample]), verbose=0)[0]
        top_idx=int(np.argmax(probs))
        category =self._label_encoder.inverse_transform([top_idx])[0]
        confidence =float(probs[top_idx])
        return{"category":category,"confidence":round(confidence*100,2)}

classifier = DocumentClassifier()