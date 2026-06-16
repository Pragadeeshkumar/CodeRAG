from abc import ABC, abstractmethod
from typing import Optional
import httpx
import google.generativeai as genai

class BaseLLM(ABC):
    """Abstract Base Class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Generates a text completion for the given prompt and system instructions."""
        pass

class GeminiLLM(BaseLLM):
    """Gemini API Provider."""
    def __init__(self, model_name: str = "gemini-2.5-flash-lite", api_key: Optional[str] = None):
        import os
        self.model_name = model_name
        self.api_key = api_key
        
        # Fallback to environment variable if not provided
        if not self.api_key or self.api_key.strip() == "":
            self.api_key = os.environ.get("GEMINI_API_KEY")
            
        # Fallback to manual reading of .env file if still not set
        if not self.api_key or self.api_key.strip() == "":
            self.api_key = self._load_key_from_env_file()
            
        if self.api_key:
            genai.configure(api_key=self.api_key)

    def _load_key_from_env_file(self) -> Optional[str]:
        import os
        try:
            # Check current or parent directories
            for env_path in [".env", "../.env", "../../.env"]:
                if os.path.exists(env_path):
                    with open(env_path, "r", encoding="utf-8") as f:
                        for line in f:
                            stripped = line.strip()
                            if stripped.startswith("GEMINI_API_KEY="):
                                parts = stripped.split("=", 1)
                                if len(parts) == 2:
                                    val = parts[1].strip()
                                    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                                        val = val[1:-1]
                                    return val
        except Exception:
            pass
        return None

    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        if not self.api_key:
            raise ValueError(
                "Gemini API key is not configured. "
                "Please configure GEMINI_API_KEY in your .env file or environment."
            )
        
        # Configure model parameters
        generation_config = {
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": 8192,
        }
        
        # Build model configuration
        model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=generation_config,
            system_instruction=system_instruction
        )
        
        response = model.generate_content(prompt)
        return response.text

class LocalLLM(BaseLLM):
    """Local OpenAI-compatible LLM Provider (for Ollama, LM Studio, etc.)."""
    def __init__(self, model_name: str, base_url: str = "http://localhost:11434/v1", api_key: str = "ollama"):
        self.model_name = model_name
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key

    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.2,
        }
        
        try:
            with httpx.Client() as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=90.0
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except httpx.HTTPError as http_err:
            raise Exception(f"HTTP error occurred while calling local LLM: {http_err}")
        except Exception as e:
            raise Exception(f"Failed to communicate with local LLM at {self.base_url}: {e}")

class PluggableLLMFactory:
    """Factory to instantiate LLM clients based on configuration."""
    @staticmethod
    def get_llm(
        provider: str, 
        model_name: str, 
        api_key: Optional[str] = None, 
        base_url: Optional[str] = None
    ) -> BaseLLM:
        if provider.lower() == "gemini":
            # Map clean names if necessary
            gemini_model = model_name
            if not gemini_model.startswith("gemini-"):
                gemini_model = "gemini-2.5-flash-lite"
            return GeminiLLM(model_name=gemini_model, api_key=api_key)
        else:
            url = base_url or "http://localhost:11434/v1"
            return LocalLLM(model_name=model_name, base_url=url, api_key=api_key or "local")
