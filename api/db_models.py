from datetime import datetime, timezone
from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime
from api.database import Base

class PredictionRecord(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    brand = Column(String)
    processor_tier = Column(String)
    ram_gb = Column(Integer)
    rom_gb = Column(Integer)
    display_size = Column(Float)
    is_dedicated_gpu = Column(Boolean)
    predicted_price = Column(Float)