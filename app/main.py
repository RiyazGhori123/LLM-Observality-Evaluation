import os
from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from .database import SessionLocal, engine, Base
from .schemas import PromptRequest
from .crud import create_request_log, get_logs, get_summary_stats, get_model_stats, save_evaluation, get_hallucinations, get_evaluation_summary, get_failed_responses
from .llm_service import generate_response
from .evaluation_service import evaluate_response

# Database tables are created via Alembic migrations
# Base.metadata.create_all(bind=engine)

app = FastAPI()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/")
def generate_root(prompt: str, db: Session = Depends(get_db)):
    try:
        response, input_tokens, output_tokens, latency = generate_response(prompt)

        log = create_request_log(
            db,
            prompt,
            response,
            os.getenv("deployment_name", "unknown_model"),
            input_tokens,
            output_tokens,
            latency
        )

        eval_result = evaluate_response(
            prompt,
            response
        )
        similarity = eval_result["similarity_score"]
        hallucination = eval_result["hallucination_flag"]

        save_evaluation(
            db,
            log.id,
            similarity,
            hallucination
        )

        print(f"Prompt: {prompt}")
        print(f"Response: {response}")

        return {
            "response": response,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency": latency,
            "similarity": similarity,
            "hallucination": hallucination
        }
    except Exception as e:
        print(f"Error in generate_root: {str(e)}")
        raise

@app.get("/logs")
def fetch_logs(db: Session = Depends(get_db)):
    logs = get_logs(db)
    return logs

@app.get("/stats/summary")
def summary_stats(db: Session = Depends(get_db)):
    return get_summary_stats(db)

@app.get("/stats/model")
def model_stats(db: Session = Depends(get_db)):
    return get_model_stats(db)

@app.get("/evaluation/summary")
def evaluation_summary(db: Session = Depends(get_db)):
    return get_evaluation_summary(db)

@app.get("/evaluation/hallucination")
def hallucination_check(db: Session = Depends(get_db)):
    return get_hallucinations(db)
    
@app.get("/evaluation/failures")
def failures(db: Session = Depends(get_db)):
    return get_failed_responses(db)