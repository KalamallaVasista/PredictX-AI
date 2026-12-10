
from pydantic import BaseModel, Field


class SensorReading(BaseModel):
    engine_id: int = Field(gt=0)
    cycle: int = Field(gt=0)

    setting_1: float
    setting_2: float

    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float

    class Config:
        extra = "forbid"


class PredictionRequest(BaseModel):
    history: list[SensorReading] = Field(min_length=5)
