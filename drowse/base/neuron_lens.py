"""neuron-lens's release on the Hub: its families, repositories and models.

neuron-lens (`stdlogits/neuron-lens <https://github.com/stdlogits/neuron-lens>`_)
publishes two repositories per model family: the lenses of record in the
model repository ``stdlogits/rs-lenses-<family>`` and the unit catalog in the
dataset ``stdlogits/neuron-lens-<family>``.  Each holds one folder per model,
named by the model id's last part, lower-cased (``Qwen/Qwen3-8B`` →
``qwen3-8b``), which is also the model's path on neuron-lens.com.  A model's
family is the folder's prefix (``qwen3.5`` is matched before ``qwen3``).

The 2.x release's ``stdlogits/rs-lenses`` and ``stdlogits/neuron-lens`` now
hold cards pointing here; nothing is read from them.

Torch-free: the lens sources (:mod:`drowse.lens.sources`) and the unit catalog
(:mod:`drowse.units.catalog`) both name repositories through this module.
"""

from __future__ import annotations

from collections.abc import Mapping

#: The release's families, in matching order (``qwen3.5`` before ``qwen3``).
FAMILIES = ("qwen3.5", "qwen3", "gemma-4", "olmo-3", "olmo-hybrid", "olmicro", "pythia")
#: A family's lens repository and catalog dataset add ``-<family>`` to these.
LENS_REPO_PREFIX = "stdlogits/rs-lenses"
CATALOG_REPO_PREFIX = "stdlogits/neuron-lens"
#: The explorer every catalogued unit links to.
SITE = "https://neuron-lens.com"

#: Every model in the release, by family, with its Hugging Face id.  Each has
#: lenses and a catalog; labels cover the post-trained models, which bases and
#: sibling checkpoints take (the catalog's ``labelled_on`` names whose), but
#: not the sparse Qwen models or Pythia.
RELEASED: Mapping[str, tuple[str, ...]] = {
    "qwen3": (
        "Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base",
        "Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base",
        "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-30B-A3B",
    ),
    "qwen3.5": (
        "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-2B-Base",
        "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B-Base",
        "Qwen/Qwen3.5-35B-A3B",
    ),
    "gemma-4": ("google/gemma-4-12B", "google/gemma-4-12B-it"),
    "olmo-3": (
        "allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO",
        "allenai/Olmo-3-7B-Instruct", "allenai/Olmo-3-7B-Think-SFT", "allenai/Olmo-3-7B-Think-DPO",
        "allenai/Olmo-3-7B-Think",
    ),
    "olmo-hybrid": (
        "allenai/Olmo-Hybrid-7B", "allenai/Olmo-Hybrid-Instruct-SFT-7B",
        "allenai/Olmo-Hybrid-Instruct-DPO-7B", "allenai/Olmo-Hybrid-Think-SFT-7B",
    ),
    "olmicro": (
        "allenai/Olmicro-275M-base", "allenai/Olmicro-450M-base", "allenai/Olmicro-810M-base",
        "allenai/Olmicro-1.4B-base", "allenai/Olmicro-2.7B-base",
    ),
    "pythia": tuple(
        f"EleutherAI/pythia-{size}"
        for size in ("14m", "70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b")
    ),
}


def model_folder(model_id: str) -> str:
    """The model's folder in its family's repositories (and its path on
    neuron-lens.com): the id's last part, lower-cased."""
    return str(model_id).strip().rsplit("/", 1)[-1].lower()


def family(model_id: str) -> str | None:
    """The release family whose naming ``model_id`` follows, or ``None``."""
    folder = model_folder(model_id)
    for name in FAMILIES:
        if folder.startswith(name + "-"):
            return name
    return None


def released_model(model_id: str) -> str | None:
    """The released model ``model_id`` names (case-insensitively), as the
    release spells it, or ``None``."""
    name = family(model_id)
    if name is None:
        return None
    wanted = str(model_id).strip().lower()
    return next((m for m in RELEASED[name] if m.lower() == wanted), None)


def lens_repo(model_id: str) -> str | None:
    """``stdlogits/rs-lenses-<family>`` for a model of a release family."""
    name = family(model_id)
    return None if name is None else f"{LENS_REPO_PREFIX}-{name}"


def catalog_repo(model_id: str) -> str | None:
    """``stdlogits/neuron-lens-<family>`` for a model of a release family."""
    name = family(model_id)
    return None if name is None else f"{CATALOG_REPO_PREFIX}-{name}"


__all__ = [
    "CATALOG_REPO_PREFIX",
    "FAMILIES",
    "LENS_REPO_PREFIX",
    "RELEASED",
    "SITE",
    "catalog_repo",
    "family",
    "lens_repo",
    "model_folder",
    "released_model",
]
