"""OpenAI-compatible API client for communicating with vLLM server."""
import base64
import json
import time
import logging
from io import BytesIO
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

import requests
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    role: str  # "user" or "assistant"
    content: List[Dict[str, Any]]


class VLMApiClient:
    """HTTP client for vLLM's OpenAI-compatible API with multimodal support.

    Communicates with the vLLM server using the OpenAI Chat Completions API format.
    Images are sent as base64-encoded data URIs.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        timeout: int = 600,
        max_retries: int = 3,
        model_name: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._model_name = model_name
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })

    @property
    def model_name(self) -> str:
        """Get the model name, auto-detected from server if not set."""
        if self._model_name is None:
            info = self.get_model_info()
            models = info.get("data", [])
            if models:
                self._model_name = models[0]["id"]
            else:
                self._model_name = "model"
        return self._model_name

    def check_health(self) -> bool:
        """Check if the vLLM server is running and healthy."""
        try:
            resp = self.session.get(
                f"{self.base_url}/models",
                timeout=10,
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def wait_for_server(self, max_wait: int = 300) -> bool:
        """Wait for the vLLM server to become ready."""
        logger.info(f"Waiting for vLLM server at {self.base_url}...")
        start = time.time()
        while time.time() - start < max_wait:
            if self.check_health():
                logger.info(f"Server ready after {time.time() - start:.0f}s.")
                return True
            time.sleep(5)
        logger.error(f"Server did not become ready within {max_wait}s.")
        return False

    def _encode_image_bytes(self, img_data: bytes, mime_type: str = "jpeg",
                              max_long_edge: int = 2048) -> str:
        """Encode raw image bytes to base64 data URI. Resize if too large.

        HR-Bench 4K images produce ~8100 vision tokens at native resolution
        (3840x2160). With vLLM default max_model_len=8192, this exceeds
        context limits. Resizing to max_long_edge=2048 reduces vision tokens
        to ~4096, fitting within 32K context alongside text tokens.
        """
        try:
            # Check and resize if needed
            img = Image.open(BytesIO(img_data))
            w, h = img.size
            max_edge = max(w, h)
            if max_edge > max_long_edge:
                scale = max_long_edge / max_edge
                new_w, new_h = int(w * scale), int(h * scale)
                img = img.resize((new_w, new_h), Image.LANCZOS)
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=90)
                img_data = buf.getvalue()
                logger.info(f"Resized image from bytes: {w}x{h} -> {new_w}x{new_h}")
        except Exception as e:
            logger.warning(f"Could not process image bytes: {e}")

        b64 = base64.b64encode(img_data).decode("utf-8")
        return f"data:image/{mime_type};base64,{b64}"

    def encode_image(self, image_path: str) -> str:
        """Encode an image file to base64 data URI."""
        with open(image_path, "rb") as f:
            img_data = f.read()

        ext = image_path.lower().split(".")[-1]
        mime_map = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "gif": "gif"}
        mime_type = mime_map.get(ext, "jpeg")

        return self._encode_image_bytes(img_data, mime_type)

    def resize_image_if_needed(self, image_path: str, max_long_edge: int = 4096) -> str:
        """Resize image if its longest edge exceeds max_long_edge.

        Returns the path to use (original or resized temp path).
        High-resolution images are downscaled to avoid memory issues with 24GB VRAM.
        """
        try:
            img = Image.open(image_path)
            w, h = img.size
            max_edge = max(w, h)
            if max_edge > max_long_edge:
                scale = max_long_edge / max_edge
                new_w, new_h = int(w * scale), int(h * scale)
                img = img.resize((new_w, new_h), Image.LANCZOS)
                import tempfile
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                img.save(tmp.name, format="JPEG", quality=90)
                logger.info(f"Resized image {image_path}: {w}x{h} -> {new_w}x{new_h}")
                return tmp.name
        except Exception as e:
            logger.warning(f"Could not resize image {image_path}: {e}")
        return image_path

    def _add_image_to_content(self, content: List[Dict], image_bytes: bytes) -> bool:
        """Add an image to the content list from raw bytes. Returns True on success."""
        try:
            data_uri = self._encode_image_bytes(image_bytes)
            content.append({
                "type": "image_url",
                "image_url": {"url": data_uri}
            })
            return True
        except Exception as e:
            logger.error(f"Error encoding image bytes: {e}")
            return False

    def chat(
        self,
        question: str,
        image_path: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a multimodal chat request to the vLLM server.

        Args:
            question: The text question to ask.
            image_path: Path to the image file (optional).
            image_bytes: Raw image bytes (optional, takes precedence over image_path).
            temperature: Sampling temperature (0.0 = greedy).
            max_tokens: Maximum tokens to generate.
            system_prompt: Optional system prompt.

        Returns:
            Dict with keys: 'text', 'raw_response', 'usage', 'error'
        """
        # Build user message content
        content = []

        # Try image_bytes first, then image_path
        image_added = False
        if image_bytes:
            image_added = self._add_image_to_content(content, image_bytes)
        elif image_path and image_path.strip():
            try:
                processed_path = self.resize_image_if_needed(image_path.strip())
                data_uri = self.encode_image(processed_path)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": data_uri}
                })
                image_added = True
            except FileNotFoundError:
                logger.warning(f"Image not found: {image_path}, proceeding text-only.")
            except Exception as e:
                logger.error(f"Error encoding image {image_path}: {e}")
                return {"text": "", "raw_response": "", "usage": {}, "error": str(e)}

        content.append({"type": "text", "text": question})

        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        # Build request body
        body = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Send request with retries
        last_error = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    timeout=self.timeout,
                )

                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    text = choice["message"]["content"]
                    return {
                        "text": text,
                        "raw_response": json.dumps(data, ensure_ascii=False),
                        "usage": data.get("usage", {}),
                        "error": None,
                    }
                else:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
                    logger.warning(f"API error (attempt {attempt+1}): {last_error}")

            except requests.Timeout:
                last_error = f"Request timeout after {self.timeout}s"
                logger.warning(f"Timeout (attempt {attempt+1})")
            except requests.RequestException as e:
                last_error = str(e)
                logger.warning(f"Request error (attempt {attempt+1}): {e}")

            if attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)  # exponential backoff

        return {"text": "", "raw_response": "", "usage": {}, "error": last_error}

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=10)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        return {}
