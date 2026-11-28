import os

from typing import Literal, Any
from ollama import Client as OllamaClient
from typesafe_sdk import TypeSafeClient


class DecisionModel:
    def __init__(
        self,
        model_type: Literal["ollama", "jev"],
        model_name: str,
        timeout: int = 120
    ) -> None:
        self.model_type = model_type.strip().lower()
        self.model_name = model_name
        self.timeout = timeout
        self.client = self._initialize_client()

    def invoke(
        self, 
        state: dict| str, 
        questions: dict,
    ) -> str:
        general_params = {
            "state": state,
            "questions": questions
        }
        if self.model_type == "ollama":
            response = self.client.systemone(
                model=self.model_name,
                **general_params,
            )
            return response
        elif self.model_type == "jev":
            response = self.client.system_one(
                **general_params
            )
            return response

        raise ValueError(f"Unknown model type: {self.model_type}")

    def _initialize_client(
        self
    ) -> Any:
        self._check_envs()
        if self.model_type == "ollama":
            return OllamaClient(
                host=os.environ.get("OLLAMA_URL"),
                timeout=self.timeout
            )
        elif self.model_type == "jev":
            return TypeSafeClient(
                api_key=os.environ.get("TYPESAFE_API_KEY"),
                timeout=self.timeout
            )

        raise ValueError(f"Unknown model type: {self.model_type}")

    def _check_envs(
        self
    ) -> bool:
        if self.model_type == "ollama":
            envs_to_check = ["OLLAMA_URL"]
            for env in envs_to_check:
                if env not in os.environ:
                    raise EnvironmentError(f"{env} environment variable is not set.")
        elif self.model_type == "jev":
            envs_to_check = ["TYPESAFE_API_KEY"]
            for env in envs_to_check:
                if env not in os.environ:
                    raise EnvironmentError(f"{env} environment variable is not set.")
        return True