import os

class LLMModel:
    OLLAMA_URL = os.getenv("OLLAMA_BASE_URL") 
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")


    def __init__(self, model_name, temperature=0, num_ctx=4096, num_predict=2048, model_framework="Ollama", tools=[], struct=None):
        self.model_name = model_name
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict

        if model_framework.lower() in ["ollama"]:
            self.model = self.get_ollama_model()
        elif model_framework.lower() in ["gemini"]:
            self.model = self.get_gemini_model()
        elif model_framework.lower() == "anthropic":
            self.model = self.get_anthropic_model()
        else:
            raise ValueError(f"Model framework '{model_framework}' not configured.")
        
        if struct:
            if model_framework.lower() == "anthropic":
                self.model = self.model.with_structured_output(struct, method="json_schema")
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
            raise ValueError("GOOGLE_API_KEY environment variable is not set.")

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
            # temperature=self.temperature,
            max_tokens=self.num_predict,
            anthropic_api_key=api_key,
        )

    def get_model(self):
        return self.model