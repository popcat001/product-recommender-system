"""Data schemas using Pydantic"""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field


class UserFeatures(BaseModel):
    """User feature representation"""
    user_id: int
    age: int = Field(ge=18, le=80)
    age_group: int = Field(ge=0, le=9)
    location: int = Field(ge=0)
    num_purchases: int = Field(default=0, ge=0)
    avg_purchase_value: float = Field(default=0.0, ge=0.0)
    last_active_days: int = Field(default=0, ge=0)


class ItemFeatures(BaseModel):
    """Item feature representation"""
    item_id: int
    category: int = Field(ge=0)
    brand: int = Field(ge=0)
    price: float = Field(gt=0)
    popularity: float = Field(default=0.0, ge=0.0)
    days_since_launch: int = Field(default=0, ge=0)
    avg_rating: float = Field(default=3.0, ge=0.0, le=5.0)
    num_reviews: int = Field(default=0, ge=0)


class InteractionData(BaseModel):
    """User-item interaction"""
    user_id: int
    item_id: int
    interaction_type: str = Field(pattern='^(view|click|purchase)$')
    timestamp: datetime
    label: int = Field(ge=0, le=1)


class CandidateItem(BaseModel):
    """Candidate item with score"""
    item_id: int
    score: float
    features: Optional[ItemFeatures] = None
    stage: str = Field(default='preranker')


class RecommendationRequest(BaseModel):
    """Recommendation request"""
    user_id: int
    num_recommendations: int = Field(default=20, ge=1, le=100)
    context: Optional[dict] = None


class RecommendationResponse(BaseModel):
    """Recommendation response"""
    user_id: int
    recommendations: List[CandidateItem]
    metadata: dict = Field(default_factory=dict)
