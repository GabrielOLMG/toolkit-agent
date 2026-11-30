from datetime import datetime

from typing import Literal
from pydantic import BaseModel, Field

from langchain.tools import tool



class CannotFulfill(BaseModel):
    reason_type: Literal["unsupported", "missing_info"] = Field(
        description="'unsupported' if no tool exists for this request. "
                    "'missing_info' if a tool could help but the request lacks needed detail."
    )
    detail: str = Field(description="Brief explanation, e.g. what kind of tool would be needed, "
                                     "or what info is missing.")

@tool(
    "cannot_fulfill",
    args_schema=CannotFulfill,
    description=(
        "Use this tool only when the request cannot be addressed using any "
        "available tool. Do not use it simply because the request can be "
        "answered without tools."
    ),
)
def cannot_fulfill_tool(reason_type: str, detail: str) -> str:
    return CannotFulfill(reason_type=reason_type, detail=detail)




tools = {"cannot_fulfill_tool": cannot_fulfill_tool}

