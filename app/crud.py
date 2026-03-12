from sqlalchemy.orm import Session
from .models import Evaluation, RequestLog
from sqlalchemy import func

def create_request_log(
    db: Session,
    prompt: str,
    response: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency: float
):
    log = RequestLog(
        prompt=prompt,
        response=response,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency=latency
    )

    db.add(log)
    db.commit()
    db.refresh(log)

    return log


def save_evaluation(db, request_id, similarity, hallucination):
    evaluation = Evaluation(
        request_id=request_id,
        similarity_score=similarity,
        hallucination_flag=hallucination
    )

    db.add(evaluation)
    db.commit()
    db.refresh(evaluation)

    return evaluation


def get_logs(db: Session, limit: int = 50):
    return db.query(RequestLog).order_by(RequestLog.created_at.desc()).limit(limit).all()


def get_summary_stats(db: Session):
    total_requests = db.query(func.count(RequestLog.id)).scalar()
    avg_latency = db.query(func.avg(RequestLog.latency)).scalar()

    total_input_tokens = db.query(func.sum(RequestLog.input_tokens)).scalar()
    total_output_tokens = db.query(func.sum(RequestLog.output_tokens)).scalar()

    return {
        "total_requests": total_requests,
        "avg_latency": avg_latency,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens
    }

def get_model_stats(db: Session):
    results = db.query(
        RequestLog.model,
        func.count(RequestLog.id).label("request_count"),
        func.avg(RequestLog.latency).label("avg_latency"),
    ).group_by(RequestLog.model).all()

    return [
        {
            "model": r.model,
            "request_count": r.request_count,
            "avg_latency": r.avg_latency
        }
        for r in results
    ]

def get_failed_responses(db):

    return db.query(Evaluation).filter(
        Evaluation.similarity_score < 0.5
    ).all()

def get_hallucinations(db):

    return db.query(Evaluation).filter(
        Evaluation.hallucination_flag == 1
    ).all()

def get_evaluation_summary(db):

    avg_score = db.query(
        func.avg(Evaluation.similarity_score)
    ).scalar()

    hallucinations = db.query(
        func.count(Evaluation.id)
    ).filter(
        Evaluation.hallucination_flag == 1
    ).scalar()

    total = db.query(func.count(Evaluation.id)).scalar()

    return {
        "average_similarity_score": float(avg_score or 0),
        "hallucination_count": hallucinations or 0,
        "total_evaluations": total or 0
    }