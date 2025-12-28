"""
SentenceTransformer embeddings with OpenAI/v1/embeddings compatible API.

This module provides a unified embeddings interface using SentenceTransformer models
that is compatible with OpenAI's /v1/embeddings API format.

Usage:
    from embeddings import SentenceTransformerEmbeddings

    # Initialize with a specific model
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Generate embeddings for a single text
    embedding = embeddings.create_embedding(text="Hello, world!")
    
    # Generate embeddings for multiple texts
    embeddings_list = embeddings.create_embeddings(texts=["Hello", "world"])
    
    # Use as OpenAI/v1/embeddings compatible API
    import json
    from flask import Flask, request, jsonify
    
    app = Flask(__name__)
    embeddings = SentenceTransformerEmbeddings()
    
    @app.route('/v1/embeddings', methods=['POST'])
    def embeddings_api():
        data = request.json
        input_text = data.get('input')
        model = data.get('model', embeddings.model_name)
        
        if isinstance(input_text, str):
            embedding = embeddings.create_embedding(text=input_text)
            response = {
                "object": "list",
                "data": [{
                    "object": "embedding",
                    "embedding": embedding.tolist(),
                    "index": 0
                }],
                "model": model,
                "usage": {
                    "prompt_tokens": len(input_text.split()),
                    "total_tokens": len(input_text.split())
                }
            }
        elif isinstance(input_text, list):
            embeddings_list = embeddings.create_embeddings(texts=input_text)
            response_data = []
            for i, embedding in enumerate(embeddings_list):
                response_data.append({
                    "object": "embedding",
                    "embedding": embedding.tolist(),
                    "index": i
                })
            response = {
                "object": "list",
                "data": response_data,
                "model": model,
                "usage": {
                    "prompt_tokens": sum(len(text.split()) for text in input_text),
                    "total_tokens": sum(len(text.split()) for text in input_text)
                }
            }
        else:
            return jsonify({"error": "Invalid input type"}), 400
            
        return jsonify(response)
"""

import numpy as np
from typing import List, Optional, Union, Dict, Any
import logging
from dataclasses import dataclass
import time

# Try to import SentenceTransformer
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMER_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Install with: pip install sentence-transformers")

# Try to import torch for GPU support detection
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class EmbeddingResponse:
    """Data class for embedding response similar to OpenAI format."""
    embedding: np.ndarray
    model: str
    object: str = "embedding"
    index: int = 0


@dataclass
class EmbeddingsResponse:
    """Data class for embeddings batch response similar to OpenAI format."""
    data: List[EmbeddingResponse]
    model: str
    object: str = "list"
    usage: Dict[str, int] = None


class SentenceTransformerEmbeddings:
    """
    SentenceTransformer embeddings with OpenAI/v1/embeddings compatible API.
    
    This class provides a unified interface for generating text embeddings
    using SentenceTransformer models, with compatibility for OpenAI's API format.
    
    Args:
        model_name (str): Name of the SentenceTransformer model to use.
                          Default: "all-MiniLM-L6-v2"
        device (str): Device to run the model on ("cpu", "cuda", "mps").
                      If None, automatically detects available device.
        cache_folder (str): Cache folder for downloaded models.
        model_kwargs (dict): Additional kwargs for SentenceTransformer.
    """
    
    # Popular SentenceTransformer models
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    MULTILINGUAL_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    LARGE_MODEL = "all-mpnet-base-v2"
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        cache_folder: Optional[str] = None,
        **model_kwargs
    ):
        if not SENTENCE_TRANSFORMER_AVAILABLE:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Please install it with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        self.device = self._determine_device(device)
        self.cache_folder = cache_folder
        self.model_kwargs = model_kwargs
        
        # Initialize logger
        self.logger = logging.getLogger(__name__)
        
        # Load model
        self._load_model()
        
        # Get model info
        self.dimensions = self.model.get_sentence_embedding_dimension()
        self.logger.info(f"Loaded model: {model_name} (dimensions: {self.dimensions})")
    
    def _determine_device(self, device: Optional[str]) -> str:
        """Determine the best available device."""
        if device:
            return device
        
        if TORCH_AVAILABLE:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        
        return "cpu"
    
    def _load_model(self):
        """Load the SentenceTransformer model."""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Prepare kwargs
            kwargs = {"device": self.device}
            if self.cache_folder:
                kwargs["cache_folder"] = self.cache_folder
            kwargs.update(self.model_kwargs)
            
            self.model = SentenceTransformer(self.model_name, **kwargs)
            
            # Warm up model with a small inference
            self.model.encode(["warmup"], show_progress_bar=False)
            self.logger.info(f"Model loaded successfully on device: {self.device}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            raise
    
    def create_embedding(
        self,
        text: str,
        normalize_embeddings: bool = True,
        **kwargs
    ) -> np.ndarray:
        """
        Create embedding for a single text.
        
        Args:
            text: Input text to embed
            normalize_embeddings: Whether to normalize embeddings to unit length
            **kwargs: Additional arguments for SentenceTransformer.encode()
            
        Returns:
            numpy.ndarray: Embedding vector
        """
        return self.create_embeddings(
            texts=[text],
            normalize_embeddings=normalize_embeddings,
            **kwargs
        )[0]
    
    def create_embeddings(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 32,
        **kwargs
    ) -> List[np.ndarray]:
        """
        Create embeddings for multiple texts.
        
        Args:
            texts: List of input texts to embed
            normalize_embeddings: Whether to normalize embeddings to unit length
            show_progress_bar: Whether to show progress bar during encoding
            batch_size: Batch size for encoding
            **kwargs: Additional arguments for SentenceTransformer.encode()
            
        Returns:
            List[numpy.ndarray]: List of embedding vectors
        """
        if not texts:
            return []
        
        start_time = time.time()
        
        # Encode texts
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=show_progress_bar,
            batch_size=batch_size,
            **kwargs
        )
        
        elapsed_time = time.time() - start_time
        self.logger.debug(
            f"Generated {len(embeddings)} embeddings in {elapsed_time:.2f}s "
            f"({len(embeddings)/elapsed_time:.1f} embeddings/s)"
        )
        
        return embeddings
    
    def to_openai_format(
        self,
        texts: Union[str, List[str]],
        model: Optional[str] = None,
        normalize_embeddings: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate embeddings in OpenAI/v1/embeddings compatible format.
        
        Args:
            texts: Single text string or list of texts
            model: Model name to include in response (defaults to self.model_name)
            normalize_embeddings: Whether to normalize embeddings
            **kwargs: Additional arguments for create_embeddings()
            
        Returns:
            Dict: Response in OpenAI format
        """
        model_name = model or self.model_name
        
        if isinstance(texts, str):
            texts_list = [texts]
            is_single = True
        else:
            texts_list = texts
            is_single = False
        
        # Generate embeddings
        embeddings = self.create_embeddings(
            texts=texts_list,
            normalize_embeddings=normalize_embeddings,
            **kwargs
        )
        
        # Calculate token count (approximate using whitespace splitting)
        if is_single:
            prompt_tokens = len(texts_list[0].split())
        else:
            prompt_tokens = sum(len(text.split()) for text in texts_list)
        
        # Build response data
        response_data = []
        for i, embedding in enumerate(embeddings):
            response_data.append({
                "object": "embedding",
                "embedding": embedding.tolist(),
                "index": i
            })
        
        response = {
            "object": "list",
            "data": response_data,
            "model": model_name,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens
            }
        }
        
        return response
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "device": self.device,
            "available_models": [
                self.DEFAULT_MODEL,
                self.MULTILINGUAL_MODEL,
                self.LARGE_MODEL
            ]
        }
    
    def change_model(
        self,
        model_name: str,
        device: Optional[str] = None,
        **kwargs
    ):
        """
        Change to a different SentenceTransformer model.
        
        Args:
            model_name: Name of the new model to load
            device: Device to run the model on (None to keep current)
            **kwargs: Additional kwargs for SentenceTransformer
        """
        if model_name == self.model_name:
            self.logger.info(f"Model {model_name} is already loaded")
            return
        
        self.logger.info(f"Changing model from {self.model_name} to {model_name}")
        
        # Update parameters
        self.model_name = model_name
        if device:
            self.device = self._determine_device(device)
        
        # Reload model
        self._load_model()
        
        # Update dimensions
        self.dimensions = self.model.get_sentence_embedding_dimension()
        self.logger.info(f"Model changed to {model_name} (dimensions: {self.dimensions})")


class FastAPIServer:
    """
    FastAPI server for OpenAI/v1/embeddings compatible API.
    
    Usage:
        server = FastAPIServer(model_name="all-MiniLM-L6-v2")
        server.run(host="0.0.0.0", port=8000)
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs):
        self.embeddings = SentenceTransformerEmbeddings(model_name=model_name, **kwargs)
        
        try:
            from fastapi import FastAPI, Request
            from fastapi.responses import JSONResponse
            import uvicorn
            self.FastAPI = FastAPI
            self.Request = Request
            self.JSONResponse = JSONResponse
            self.uvicorn = uvicorn
            self.FASTAPI_AVAILABLE = True
        except ImportError:
            self.FASTAPI_AVAILABLE = False
            print("Warning: FastAPI not installed. Install with: pip install fastapi uvicorn")
    
    def create_app(self):
        """Create FastAPI application with embeddings endpoints."""
        if not self.FASTAPI_AVAILABLE:
            raise ImportError(
                "FastAPI is not installed. "
                "Please install it with: pip install fastapi uvicorn"
            )
        
        app = self.FastAPI(title="SentenceTransformer Embeddings API")
        
        @app.post("/v1/embeddings")
        async def create_embeddings(request: self.Request):
            """OpenAI compatible embeddings endpoint."""
            data = await request.json()
            input_text = data.get("input")
            model = data.get("model", self.embeddings.model_name)
            
            if not input_text:
                return self.JSONResponse(
                    {"error": "Missing required field: input"},
                    status_code=400
                )
            
            try:
                response = self.embeddings.to_openai_format(
                    texts=input_text,
                    model=model
                )
                return self.JSONResponse(response)
            except Exception as e:
                return self.JSONResponse(
                    {"error": str(e)},
                    status_code=500
                )
        
        @app.get("/v1/models")
        async def list_models():
            """List available models."""
            return self.JSONResponse({
                "object": "list",
                "data": [{
                    "id": self.embeddings.model_name,
                    "object": "model",
                    "created": 1677610602,
                    "owned_by": "sentence-transformers"
                }]
            })
        
        @app.get("/health")
        async def health_check():
            """Health check endpoint."""
            return self.JSONResponse({"status": "healthy"})
        
        @app.get("/info")
        async def get_info():
            """Get model information."""
            return self.JSONResponse(self.embeddings.get_model_info())
        
        return app
    
    def run(self, host: str = "0.0.0.0", port: int = 8000, **uvicorn_kwargs):
        """
        Run the FastAPI server.
        
        Args:
            host: Host to bind to
            port: Port to listen on
            **uvicorn_kwargs: Additional kwargs for uvicorn.run
        """
        if not self.FASTAPI_AVAILABLE:
            raise ImportError(
                "FastAPI is not installed. "
                "Please install it with: pip install fastapi uvicorn"
            )
        
        app = self.create_app()
        
        print(f"Starting embeddings server on http://{host}:{port}")
        print(f"Model: {self.embeddings.model_name}")
        print(f"Dimensions: {self.embeddings.dimensions}")
        print(f"OpenAI compatible endpoint: POST /v1/embeddings")
        
        self.uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)


def main():
    """Command-line interface for embeddings server."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="SentenceTransformer Embeddings Server with OpenAI compatible API"
    )
    parser.add_argument(
        "--model",
        default="C:/Qwen3-Embedding-0.6B",
        help="SentenceTransformer model name (default: all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=6703,
        help="Port to listen on (default: 6703)"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        help="Device to run model on (auto-detected if not specified)"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # Start server
    server = FastAPIServer(model_name=args.model, device=args.device)
    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
