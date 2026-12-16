
from typing import Literal
from pydantic import BaseModel, Field


BottleStatus = Literal["defective", "not_defective"]

DefectType = Literal[
    "broken_large",
    "broken_small",
    "contamination",
    "good"
]


class PredictionResponse(BaseModel):
    status: BottleStatus
    anomaly_score: float = Field(ge=0, le=1)
    defect_type: DefectType
    mask: str | None = None
    image: str | None = None
