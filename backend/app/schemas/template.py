from typing import List, Optional

from pydantic import BaseModel, Field


class PromptTemplateCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    category: str = Field(default="general", min_length=2, max_length=64)
    description: str = Field(default="", max_length=300)
    content: str = Field(..., min_length=5, max_length=16000)
    default_policy: str = Field(default="balanced")


class PromptTemplateResponse(BaseModel):
    id: str
    name: str
    category: str
    description: str
    content: str
    variables: List[str]
    default_policy: str
    is_builtin: bool
    created_at: Optional[str] = None
