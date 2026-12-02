from enum import Enum

class AgentStatus(str, Enum):
    INITIALIZED = "initialized"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"