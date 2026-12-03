
import os

from typing import Any


class LLMModel:
    OLLAMA_URL = os.getenv("OLLAMA_BASE_URL")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    def __init__(
        self,
        model_name: str,
        temperature: float | None = 0,
        num_ctx: int = 4096,
        num_predict: int = 2048,
        model_framework: str = "Ollama",
        tools: list | None = None,
        struct: Any = None,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict

        framework = model_framework.lower()

        if framework == "ollama":
            self.model = self.get_ollama_model()

        elif framework == "gemini":
            self.model = self.get_gemini_model()

        elif framework == "anthropic":
            self.model = self.get_anthropic_model()

        elif framework == "openai":
            self.model = self.get_openai_model()

        else:
            raise ValueError(
                f"Model framework '{model_framework}' not configured."
            )

        if struct:
            if framework == "anthropic":
                self.model = self.model.with_structured_output(
                    struct,
                    method="json_schema",
                )
            else:
                self.model = self.model.with_structured_output(struct)

        elif tools:
            self.model = self.model.bind_tools(tools)

    def get_ollama_model(self):
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=self.OLLAMA_URL,
            model=self.model_name,
            temperature=self.temperature,
            num_ctx=self.num_ctx,
            num_predict=self.num_predict,
        )

    def get_gemini_model(self):
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = self.GOOGLE_API_KEY
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY environment variable is not set."
            )

        return ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            max_output_tokens=self.num_predict,
            google_api_key=api_key,
        )

    def get_anthropic_model(self):
        from langchain_anthropic import ChatAnthropic

        api_key = self.ANTHROPIC_API_KEY
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is not set."
            )

        return ChatAnthropic(
            model=self.model_name,
            max_tokens=self.num_predict,
            anthropic_api_key=api_key,
        )

    def get_openai_model(self):
        from langchain_openai import ChatOpenAI

        api_key = self.OPENAI_API_KEY
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set."
            )

        kwargs = {
            "model": self.model_name,
            "max_tokens": self.num_predict,
            "api_key": api_key,
        }

        # if self.temperature is not None:
        #     kwargs["temperature"] = self.temperature

        return ChatOpenAI(**kwargs)

    def get_model(self):
        return self.model
