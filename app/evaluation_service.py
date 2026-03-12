from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Initialize OpenAI client
client = OpenAI()


def get_embedding(text: str):
    """
    Generate embedding vector using OpenAI embedding model
    """

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


def evaluate_response(prompt: str, response: str):
    """
    Evaluate LLM response quality using semantic similarity
    between prompt and response embeddings.
    """

    try:

        # Generate embeddings
        prompt_embedding = get_embedding(prompt)
        response_embedding = get_embedding(response)

        # Convert to numpy arrays
        prompt_vector = np.array(prompt_embedding).reshape(1, -1)
        response_vector = np.array(response_embedding).reshape(1, -1)

        # Calculate cosine similarity
        similarity = cosine_similarity(prompt_vector, response_vector)[0][0]

        # Basic hallucination detection
        hallucination_flag = 0

        if similarity < 0.5:
            hallucination_flag = 1

        return {
            "similarity_score": float(similarity),
            "hallucination_flag": hallucination_flag
        }

    except Exception as e:

        print(f"Evaluation Error: {e}")

        return {
            "similarity_score": 0.0,
            "hallucination_flag": 1
        }