"""Where llama.cpp keeps downloaded models, and how much room is left.

llama.cpp stores models in the standard Hugging Face hub cache, resolved
the same way ``huggingface_hub`` does it. Each repository lives in
``models--<user>--<repo>/``; its files appear under
``snapshots/<revision>/`` as symlinks into ``blobs/``.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
QUANT_BOUNDARY = "-_."


def hf_hub_cache_dir(environ=None) -> Path:
    """The Hugging Face hub cache directory.

    Checks ``HF_HUB_CACHE`` (and its legacy name ``HUGGINGFACE_HUB_CACHE``),
    then ``HF_HOME/hub``, then ``$XDG_CACHE_HOME/huggingface/hub``, then
    ``~/.cache/huggingface/hub``. The directory may not exist yet.
    """
    env = os.environ if environ is None else environ
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(name):
            return Path(os.path.expanduser(env[name]))
    if env.get("HF_HOME"):
        return Path(os.path.expanduser(env["HF_HOME"])) / "hub"
    cache_home = env.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(os.path.expanduser(cache_home)) / "huggingface" / "hub"


def nearest_existing_parent(path: Path) -> Path:
    """``path`` itself if it exists, otherwise its closest existing ancestor."""
    path = Path(os.path.abspath(path))
    while not path.exists():
        if path.parent == path:
            break
        path = path.parent
    return path


def disk_info(cache_dir: Path | None = None) -> dict:
    """Free space on the volume holding the hub cache.

    Returns ``cache_dir`` (string), ``cache_exists``, ``checked_path`` (the
    directory actually measured), ``total``, ``used`` and ``free`` in bytes,
    and ``error`` (None unless measuring failed, in which case the byte
    counts are None).
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else hf_hub_cache_dir()
    checked = nearest_existing_parent(cache_dir)
    info = {
        "cache_dir": str(cache_dir),
        "cache_exists": cache_dir.is_dir(),
        "checked_path": str(checked),
        "total": None,
        "used": None,
        "free": None,
        "error": None,
    }
    try:
        usage = shutil.disk_usage(checked)
    except OSError as ex:
        info["error"] = str(ex)
    else:
        info.update(total=usage.total, used=usage.used, free=usage.free)
    return info


def split_model_id(model_id: str) -> tuple[str, str | None]:
    """``user/repo:QUANT`` -> ``("user/repo", "QUANT")``; the quant may be None."""
    repo, sep, quant = model_id.partition(":")
    return repo, (quant if sep and quant else None)


def repo_cache_dir(repo: str, cache_dir: Path | None = None) -> Path | None:
    """The ``models--user--repo`` directory for ``repo``, or None if absent.

    Falls back to a case-insensitive match, since Hugging Face repository
    names are case-insensitive.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else hf_hub_cache_dir()
    if "/" not in repo:
        return None
    name = "models--" + repo.replace("/", "--")
    exact = cache_dir / name
    if exact.is_dir():
        return exact
    try:
        entries = list(cache_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        if entry.name.lower() == name.lower() and entry.is_dir():
            return entry
    return None


def _ends_with_quant(text: str, quant: str) -> bool:
    text = text.upper()
    if not text.endswith(quant):
        return False
    before = len(text) - len(quant) - 1
    return before < 0 or text[before] in QUANT_BOUNDARY


def file_matches_quant(relative_path: str, quant: str) -> bool:
    """Whether a ``.gguf`` file inside a repository belongs to ``quant``.

    ``Qwen3.5-4B-UD-Q4_K_XL.gguf`` matches ``Q4_K_XL``, shard names like
    ``model-Q8_0-00001-of-00002.gguf`` match ``Q8_0``, and files in a
    directory named after the quant (``Q4_K_M/model-00001-of-00002.gguf``)
    match too. ``Q4_K`` does not match ``Q4_K_M``. ``mmproj`` files never
    match. Case-insensitive, like llama-server's own quant matching.
    """
    parts = relative_path.replace("\\", "/").split("/")
    filename = parts[-1]
    if not filename.lower().endswith(".gguf") or filename.lower().startswith("mmproj"):
        return False
    quant = quant.upper()
    stem = SHARD_SUFFIX.sub("", filename[: -len(".gguf")])
    if _ends_with_quant(stem, quant):
        return True
    return len(parts) > 1 and _ends_with_quant(parts[-2], quant)


def model_size_on_disk(model_id: str, cache_dir: Path | None = None) -> int | None:
    """Bytes used by a ``user/repo:QUANT`` model in the hub cache, or None.

    Sums every ``.gguf`` file matching the quant (all shards, in any
    subdirectory, in every snapshot) following symlinks to their blobs and
    counting each blob once. Returns None when there is no quant, the
    repository is not cached, or no file matches: the size is unknown.
    """
    repo, quant = split_model_id(model_id)
    if not quant:
        return None
    repo_dir = repo_cache_dir(repo, cache_dir)
    if repo_dir is None:
        return None
    snapshots = repo_dir / "snapshots"
    seen = set()
    total = 0
    found = False
    for root, _dirs, files in os.walk(snapshots):
        for filename in files:
            path = os.path.join(root, filename)
            relative = os.path.relpath(path, snapshots).split(os.sep, 1)[-1]
            if not file_matches_quant(relative, quant):
                continue
            try:
                real = os.path.realpath(path)
                size = os.stat(real).st_size
            except OSError:
                continue
            found = True
            if real in seen:
                continue
            seen.add(real)
            total += size
    return total if found else None


PARTIAL_SUFFIX = ".downloadInProgress"


def download_blobs(model_id: str, cache_dir: Path | None = None) -> list[dict] | None:
    """The files in a repository's ``blobs`` directory, for download progress.

    llama-server writes each file to ``blobs/<sha256>.downloadInProgress``
    and renames it to ``blobs/<sha256>`` when complete. Returns a list of
    ``{"oid": sha256, "size": bytes on disk, "partial": bool}``, or None
    when the repository has no cache directory yet. The sha256 is the
    ``lfs.oid`` Hugging Face reports for the file, so a caller that knows
    the expected files can work out how much of each has arrived.
    """
    repo, _quant = split_model_id(model_id)
    repo_dir = repo_cache_dir(repo, cache_dir)
    if repo_dir is None:
        return None
    blobs = []
    try:
        entries = sorted((repo_dir / "blobs").iterdir())
    except OSError:
        return blobs
    for entry in entries:
        try:
            if not entry.is_file():
                continue
            size = entry.stat().st_size
        except OSError:
            continue
        partial = entry.name.endswith(PARTIAL_SUFFIX)
        oid = entry.name[: -len(PARTIAL_SUFFIX)] if partial else entry.name
        blobs.append({"oid": oid, "size": size, "partial": partial})
    return blobs
