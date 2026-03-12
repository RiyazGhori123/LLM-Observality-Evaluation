import time
import tiktoken
from openai import OpenAI
import os
from dotenv import load_dotenv
import httpx

load_dotenv()

endpoint = os.getenv("endpoint")
api_key = os.getenv("OPENAI_API_KEY")
deployment_name = os.getenv("deployment_name")

# Create a custom httpx client with SSL verification disabled
http_client = httpx.Client(verify=False)

client = OpenAI(
    base_url=endpoint,
    api_key=api_key,
    http_client=http_client
)

def generate_response(prompt: str):
    start = time.time()

    response = client.chat.completions.create(
        model=deployment_name,
        messages= [{"role": "user", "content": prompt}]
    )

    latency = time.time() - start
    output_text = response.choices[0].message.content

    # Try to get encoding for the model, fallback to cl100k_base if model is not recognized
    try:
        encoding = tiktoken.encoding_for_model(deployment_name)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    
    input_tokens = len(encoding.encode(prompt))
    output_tokens = len(encoding.encode(output_text))

    return output_text, input_tokens, output_tokens, latency