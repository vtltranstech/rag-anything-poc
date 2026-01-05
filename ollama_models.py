"""
Ollama Model Integration for RAG-Anything

This module provides wrapper functions to use Ollama models instead of OpenAI.
Uses llama3.2:8b for LLM and nomic-embed-text for embeddings.
"""

import logging
import json
from typing import List, Dict, Any, Optional, Union
import requests
import numpy as np

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama API."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama client.

        Args:
            base_url: Base URL for Ollama API (default: http://localhost:11434)
        """
        self.base_url = base_url.rstrip("/")
        self.generate_url = f"{self.base_url}/api/generate"
        self.chat_url = f"{self.base_url}/api/chat"
        self.embeddings_url = f"{self.base_url}/api/embeddings"

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        Generate text using Ollama.

        Args:
            model: Model name (e.g., "llama3.2:8b")
            prompt: User prompt
            system: Optional system prompt
            temperature: Sampling temperature
            **kwargs: Additional parameters

        Returns:
            Generated text
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                **kwargs.get("options", {})
            }
        }

        if system:
            payload["system"] = system

        try:
            response = requests.post(self.generate_url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama generate error: {e}")
            raise

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        Chat using Ollama (supports multimodal with llava-style models).

        Args:
            model: Model name
            messages: List of message dictionaries
            temperature: Sampling temperature
            **kwargs: Additional parameters

        Returns:
            Generated response
        """
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                **kwargs.get("options", {})
            }
        }

        try:
            response = requests.post(self.chat_url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            # Extract the message content
            message = result.get("message", {})
            return message.get("content", "")

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama chat error: {e}")
            raise

    def embed(self, model: str, texts: Union[str, List[str]]) -> List[List[float]]:
        """
        Generate embeddings using Ollama.

        Args:
            model: Embedding model name (e.g., "nomic-embed-text")
            texts: Single text or list of texts

        Returns:
            List of embedding vectors
        """
        # Ensure texts is a list
        if isinstance(texts, str):
            texts = [texts]

        all_embeddings = []

        for i, text in enumerate(texts):
            try:
                # Truncate very long texts
                max_length = 8000  # Safe limit for most embedding models
                text_length = len(text)
                if text_length > max_length:
                    logger.warning(f"[{i+1}/{len(texts)}] Truncating text from {text_length} to {max_length} chars")
                    text = text[:max_length]

                logger.info(f"[{i+1}/{len(texts)}] Calling Ollama embedding API for text ({text_length} chars)...")

                payload = {
                    "model": model,
                    "prompt": text
                }

                response = requests.post(self.embeddings_url, json=payload, timeout=120)
                response.raise_for_status()
                result = response.json()

                embedding = result.get("embedding", [])

                if embedding and len(embedding) > 0:
                    logger.info(f"[{i+1}/{len(texts)}] ✅ SUCCESS - Got embedding with {len(embedding)} dims")
                    all_embeddings.append(embedding)
                else:
                    logger.error(f"[{i+1}/{len(texts)}] ❌ Empty embedding returned!")
                    all_embeddings.append([0.0] * 768)

            except requests.exceptions.RequestException as e:
                logger.error(f"[{i+1}/{len(texts)}] ❌ Ollama API error (text length: {len(text)}): {e}")
                logger.warning(f"[{i+1}/{len(texts)}] Using zero vector as fallback")
                all_embeddings.append([0.0] * 768)  # nomic-embed-text dimension

        # Convert to numpy array as expected by LightRAG
        return np.array(all_embeddings)


# Global Ollama client instance
_ollama_client = None


def get_ollama_client(base_url: str = "http://localhost:11434") -> OllamaClient:
    """Get or create global Ollama client instance."""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient(base_url)
    return _ollama_client


# LightRAG-compatible wrapper functions

def ollama_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    history_messages: List[Dict[str, str]] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    **kwargs
) -> str:
    """
    LightRAG-compatible completion function using Ollama.

    This function mimics the signature of openai_complete_if_cache from LightRAG.

    Args:
        model: Ollama model name (e.g., "llama3.2:8b")
        prompt: User prompt
        system_prompt: Optional system prompt
        history_messages: Optional conversation history
        messages: Optional messages in OpenAI format (for multimodal)
        **kwargs: Additional parameters

    Returns:
        Generated text
    """
    client = get_ollama_client()

    # Handle multimodal messages format (for vision models)
    if messages:
        # Convert OpenAI-style messages to Ollama format
        ollama_messages = []

        for msg in messages:
            if msg is None:
                continue

            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Handle multimodal content (images)
            if isinstance(content, list):
                # Ollama expects base64 images in the message
                text_parts = []
                images = []

                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif item.get("type") == "image_url":
                        # Extract base64 image data
                        image_url = item.get("image_url", {}).get("url", "")
                        if image_url.startswith("data:image"):
                            # Extract base64 data after comma
                            base64_data = image_url.split(",", 1)[-1]
                            images.append(base64_data)

                ollama_msg = {
                    "role": role,
                    "content": " ".join(text_parts)
                }

                if images:
                    ollama_msg["images"] = images

                ollama_messages.append(ollama_msg)
            else:
                ollama_messages.append({
                    "role": role,
                    "content": content
                })

        # Use chat endpoint for multimodal
        # Note: For vision, you might need llava or similar vision model
        # For now, we'll use the text model and log a warning
        logger.warning(
            "Multimodal (vision) request detected. "
            "Using text model - consider using a vision model like llava for better results."
        )
        return client.chat(model, ollama_messages, **kwargs)

    # Standard text completion
    # Build messages from history if provided
    if history_messages:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        return client.chat(model, messages, **kwargs)
    else:
        return client.generate(model, prompt, system=system_prompt, **kwargs)


def ollama_embed(
    texts: Union[str, List[str]],
    model: str = "nomic-embed-text",
    **kwargs
) -> List[List[float]]:
    """
    LightRAG-compatible embedding function using Ollama.

    This function mimics the signature of openai_embed from LightRAG.

    Args:
        texts: Single text or list of texts
        model: Embedding model name (default: "nomic-embed-text")
        **kwargs: Additional parameters (for compatibility)

    Returns:
        List of embedding vectors
    """
    client = get_ollama_client()
    return client.embed(model, texts)


# Additional helper for vision model (if needed)
def ollama_vision_complete(
    model: str,
    prompt: str,
    image_data: str,
    system_prompt: Optional[str] = None,
    **kwargs
) -> str:
    """
    Vision completion using Ollama vision models (e.g., llava).

    Args:
        model: Vision model name (e.g., "llava")
        prompt: User prompt
        image_data: Base64-encoded image data
        system_prompt: Optional system prompt
        **kwargs: Additional parameters

    Returns:
        Generated text
    """
    client = get_ollama_client()

    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({
        "role": "user",
        "content": prompt,
        "images": [image_data]
    })

    return client.chat(model, messages, **kwargs)
