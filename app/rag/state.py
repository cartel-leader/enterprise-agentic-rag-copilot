from typing import List, Literal #list for list(array) and literal for defining the type of the variable like the bracket ki sirf good weak hi hoskta
from typing_extensions import TypedDict #typeddict for making structures
from pydantic import BaseModel, Field #basemodel used for making class for the state of the RAG model and field for defining the field/metadata/resitrictions of the class
from langchain_core.documents import Document #document is used for defining the document structure in the RAG model

class RouteDecision(BaseModel):
    route : Literal["kb","direct"] = Field(description="kb for IT/support questions; direct for greetings/simple chat")

class EvidenceGrade(BaseModel):
    grade: Literal["good","weak"] = Field(description="Whether the evidence is sufficient to answer")

class AgentState(TypedDict):
    question : str
    current_query : str
    kb_docs : List[Document]
    web_results : str
    kb_grade : str
    web_grade : str
    answer: str
    source_used : str
    retry_count : int
    trace: List[str]
    citations: List[dict]
    