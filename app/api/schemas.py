from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

TraceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=3000)
    ]


class Citation(BaseModel):
    title: str
    url: str
    type: Literal["web", "private_kb"]
    chunk_id: str
    document_id: str
    label: str = Field(pattern=r"^E[1-9][0-9]*$")


class QueryResponse(BaseModel):
    answer: str = Field(min_length=1)
    source_used: Literal["private_kb", "web_search", "direct", "insufficient_evidence"]
    trace_id: TraceId
    trace: list[str]
    citations: list[Citation]
    rewritten_query: str


class Health(BaseModel):
    status: Literal["ok"]
    service: str


class UploadResponse(BaseModel):
    message: str
    file: str
    chunks: int
    ids_created: int


class ApiError(BaseModel):
    code: str
    message: str
    trace_id: TraceId


class Ready(BaseModel):
    status: Literal["ready"]
    retrieval: Literal["checked", "configured"]
    inference: Literal["checked", "configured"]
