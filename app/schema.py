from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="SMS message text")


class PredictResponse(BaseModel):
    label: str
    spam_probability: float
    ham_probability: float
