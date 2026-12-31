"""Hand cached GPU memory back after a local forward pass."""
import logging

logger = logging.getLogger(__name__)


def release_gpu_cache() -> None:
    """Free the allocator's cached blocks. A failure is logged and never fails the request.

    The MPS and CUDA allocators keep every padded shape they have seen. Under the evaluation's load the
    embedder and reranker held about 10 GB of driver memory on MPS; releasing after each pass held 5 to 7 GB
    with no measurable change in speed.
    """
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug("GPU cache release failed: %s", exc)
