import traceback
from typing import Optional
from pydantic import BaseModel

class ErrorInfo(BaseModel):
    node: str
    error_type: str        
    error_message: str     
    full_traceback: str    
    file: Optional[str] = None
    line: Optional[int] = None
    function: Optional[str] = None

    def to_markdown(self) -> str:
        location = []

        if self.file:
            location.append(f"`{self.file}`")

        if self.line is not None:
            location.append(f"line `{self.line}`")

        if self.function:
            location.append(f"function `{self.function}`")

        location_str = " — ".join(location) if location else "Unknown"

        return f"""## Error Information

- **Node:** `{self.node}`
- **Error Type:** `{self.error_type}`
- **Error Message:** {self.error_message}
- **Location:** {location_str}

### Traceback

```text
{self.full_traceback}
```"""
    
def build_error_info(node: str, err: Exception) -> ErrorInfo:
    tb = traceback.extract_tb(err.__traceback__)
    last_frame = tb[-1] if tb else None  # the innermost frame — where it actually failed

    return ErrorInfo(
        node=node,
        error_type=type(err).__name__,
        error_message=str(err),
        full_traceback=traceback.format_exc(),
        file=last_frame.filename if last_frame else None,
        line=last_frame.lineno if last_frame else None,
        function=last_frame.name if last_frame else None,
    )