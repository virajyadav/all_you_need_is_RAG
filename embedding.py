
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any, Tuple



class EmbeddingManager:

    def __init__(self,model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):

        """Load the sentence transformer model"""

        try:
            print(f"Loading the embedding model {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model Loaded succesfully , Embedding dimession: {self.model.get_sentence_embedding_dimension()} ")
        except Exception as e:
            print("Error occured while loading the model {}".format(e))
            raise

    
    def generate_embedding(self, texts: List[str]) -> np.ndarray:
        """
        Docstring for generate_emebedding
        
        :param self: Description
        :param texts: Description
        :type texts: List[str]
        :return: Description
        :rtype: Any
        """

        if not self.model:
            raise ValueError("Model not loaded")
        
        print(f"Generating embedding for the {len(texts)} texts ...")
        embeddings = self.model.encode(texts,show_progress_bar=True)
        print(f"Generated embeddings with shape : {embeddings.shape}")
        return embeddings



    
if __name__== "__main__":
    embeddding = EmbeddingManager()
    text_embedding = embeddding.generate_emebedding(["My name is viraj","i work on latest ai"])
    print(text_embedding.shape)
