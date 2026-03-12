from sqlalchemy import Column, Integer, String, Float, TIMESTAMP, Text
from sqlalchemy.sql import func
from .database import Base

class RequestLog(Base):
    __tablename__ = "request_logs"
    id = Column(Integer, primary_key=True, index=True)
    prompt = Column(Text)
    response = Column(Text)
    model = Column(String)
    input_tokens = Column(Integer)
    output_tokens = Column(Integer)
    latency = Column(Float)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now())


class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(Integer)
    similarity_score = Column(Float)
    hallucination_flag = Column(Integer)