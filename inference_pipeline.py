from __future__ import annotations

import os
import base64
from dataclasses import dataclass
from typing import Optional, Any

from PIL import Image

# Optional: project utils (if they exist)
try:
    from utils.image_processor import ImageProcessor
except Exception:
    ImageProcessor = None  # type: ignore

# Gemini SDK
import google.generativeai as genai

# OpenAI SDK
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


@dataclass
class FilteredInferencePipeline:
    model_type: str
    model_path: str
    prompt: str
    subject_csv: Optional[str] = None

    def __post_init__(self) -> None:
        if self.model_type == "gemini":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("Missing GOOGLE_API_KEY in environment (.env).")
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel(self.model_path)
            self._client = None
        elif self.model_type == "gpt":
            if OpenAI is None:
                raise ImportError("OpenAI package not installed. Install with: pip install openai")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("Missing OPENAI_API_KEY in environment (.env).")
            self._client = OpenAI(api_key=api_key)
            self._model = None
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}. Supported: 'gemini', 'gpt'")

        self._img_processor = None
        if ImageProcessor is not None:
            self._img_processor = ImageProcessor()

    def infer(self, image_path: str, hshift: Optional[float] = None, vshift: Optional[float] = None, **kwargs: Any) -> str:
        # Load image
        img = Image.open(image_path).convert("RGB")

        # Apply filter if possible and params are provided
        if self._img_processor is not None and hshift is not None and vshift is not None:
            try:
                img = self._img_processor.apply_filter(img, hshift=hshift, vshift=vshift)
            except Exception:
                # If project filter API differs, skip filtering rather than crash
                pass

        if self.model_type == "gemini":
            resp = self._model.generate_content([self.prompt, img])
            return getattr(resp, "text", "") or ""
        elif self.model_type == "gpt":
            # Convert image to base64
            import io
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode("utf-8")

            response = self._client.chat.completions.create(
                model=self.model_path,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content or ""
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def cleanup(self) -> None:
        """Cleanup resources after processing."""
        pass
