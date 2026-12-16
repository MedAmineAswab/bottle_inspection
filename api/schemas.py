
from typing import Literal
from pydantic import BaseModel


BottleStatus = Literal["defective", "not_defective"]

DefectType = Literal[
    "broken_large",
    "broken_small",
    "contamination",
    "good"
] | None


class PredictionResponse(BaseModel):
    status: BottleStatus
    anomaly_score: float
    defect_type: DefectType = None
    mask: str | None = None
    image: str | None = None