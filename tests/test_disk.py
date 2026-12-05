import os
from pathlib import Path

import pytest

from datasette_llama_server.disk import (
    disk_info,
    download_blobs,
    file_matches_quant,
    hf_hub_cache_dir,
    model_size_on_disk,
    nearest_existing_parent,
    repo_cache_dir,
    split_model_id,
)


@pytest.mark.parametrize(
    "environ,expected",
    [
        ({"HF_HUB_CACHE": "/a/hub", "HF_HOME": "/b"}, "/a/hub"),
        ({"HUGGINGFACE_HUB_CACHE": "/legacy"}, "/legacy"),
        ({"HF_HOME": "/b", "XDG_CACHE_HOME": "/x"}, "/b/hub"),
        ({"XDG_CACHE_HOME": "/x"}, "/x/huggingface/hub"),
        ({}, os.path.expanduser("~/.cache/huggingface/hub")),
        ({"HF_HUB_CACHE": ""}, os.path.expanduser("~/.cache/huggingface/hub")),
    ],
)
def test_hf_hub_cache_dir(environ, expected):
    assert hf_hub_cache_dir(environ) == Path(expected)


def test_hf_hub_cache_dir_expands_user():
    assert hf_hub_cache_dir({"HF_HOME": "~/hf"}) == Path(os.path.expanduser("~/hf/hub"))


def test_nearest_existing_parent(tmp_path):
    assert nearest_existing_parent(tmp_path) == tmp_path
    assert nearest_existing_parent(tmp_path / "a" / "b" / "c") == tmp_path


def test_disk_info_missing_cache_measures_parent(tmp_path):
    info = disk_info(tmp_path / "huggingface" / "hub")
    assert info["cache_dir"] == str(tmp_path / "huggingface" / "hub")
    assert info["cache_exists"] is False
    assert info["checked_path"] == str(tmp_path)
    assert info["error"] is None
    assert info["free"] > 0
    assert info["total"] >= info["free"]


def test_disk_info_existing_cache(tmp_path):
    info = disk_info(tmp_path)
    assert info["cache_exists"] is True
    assert info["checked_path"] == str(tmp_path)


def test_disk_info_uses_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    assert disk_info()["cache_dir"] == str(tmp_path / "cache")


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("user/repo:Q4_K_M", ("user/repo", "Q4_K_M")),
        ("user/repo", ("user/repo", None)),
        ("user/repo:", ("user/repo", None)),
    ],
)
def test_split_model_id(model_id, expected):
    assert split_model_id(model_id) == expected


@pytest.mark.parametrize(
    "path,quant,expected",
    [
        ("Qwen3.5-4B-UD-Q4_K_XL.gguf", "Q4_K_XL", True),
        ("Qwen3.5-4B-UD-Q4_K_XL.gguf", "q4_k_xl", True),
        ("Qwen3.5-4B-Q4_K_M.gguf", "Q4_K_M", True),
        ("Qwen3.5-4B-Q4_K_M.gguf", "Q4_K", False),
        ("Qwen3.5-4B-Q4_K_M.gguf", "K_M", True),
        ("Qwen3.5-4B-IQ4_XS.gguf", "Q4_XS", False),
        ("model-Q8_0-00001-of-00003.gguf", "Q8_0", True),
        ("Q4_K_M/model-00001-of-00002.gguf", "Q4_K_M", True),
        ("BF16/model-BF16-00002-of-00002.gguf", "BF16", True),
        ("mmproj-BF16.gguf", "BF16", False),
        ("model-Q4_K_M.bin", "Q4_K_M", False),
        ("Q4_K_M", "Q4_K_M", False),
    ],
)
def test_file_matches_quant(path, quant, expected):
    assert file_matches_quant(path, quant) is expected


def make_repo(cache, repo, files, revision="abc123"):
    """Build an HF-cache-shaped repo: snapshot symlinks pointing at blobs."""
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    blobs = repo_dir / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    snapshot = repo_dir / "snapshots" / revision
    (repo_dir / "refs").mkdir(exist_ok=True)
    (repo_dir / "refs" / "main").write_text(revision)
    for name, size in files.items():
        blob = blobs / f"blob-{abs(hash(name))}-{size}"
        blob.write_bytes(b"x" * size)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return repo_dir


def test_model_size_single_file(tmp_path):
    make_repo(
        tmp_path,
        "unsloth/Qwen3.5-4B-GGUF",
        {
            "Qwen3.5-4B-UD-Q4_K_XL.gguf": 1000,
            "mmproj-BF16.gguf": 300,
            "Qwen3.5-4B-Q8_0.gguf": 50,
        },
    )
    assert model_size_on_disk("unsloth/Qwen3.5-4B-GGUF:Q4_K_XL", tmp_path) == 1000
    assert model_size_on_disk("unsloth/Qwen3.5-4B-GGUF:Q8_0", tmp_path) == 50


def test_model_size_shards_in_subdirectory(tmp_path):
    make_repo(
        tmp_path,
        "org/Big-GGUF",
        {
            "Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf": 700,
            "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf": 300,
            "Q8_0/Big-Q8_0-00001-of-00002.gguf": 5,
        },
    )
    assert model_size_on_disk("org/Big-GGUF:Q4_K_M", tmp_path) == 1000


def test_model_size_counts_shared_blob_once(tmp_path):
    repo_dir = make_repo(tmp_path, "org/m-GGUF", {"m-Q4_K_M.gguf": 100}, "rev1")
    other = repo_dir / "snapshots" / "rev2"
    other.mkdir()
    target = os.readlink(repo_dir / "snapshots" / "rev1" / "m-Q4_K_M.gguf")
    (other / "m-Q4_K_M.gguf").symlink_to(target)
    assert model_size_on_disk("org/m-GGUF:Q4_K_M", tmp_path) == 100


def test_model_size_case_insensitive_repo(tmp_path):
    make_repo(tmp_path, "Org/Model-GGUF", {"Model-Q4_K_M.gguf": 10})
    assert repo_cache_dir("org/model-gguf", tmp_path).name.lower() == "models--org--model-gguf"
    assert model_size_on_disk("org/model-gguf:q4_k_m", tmp_path) == 10


@pytest.mark.parametrize(
    "model_id",
    [
        "org/missing-GGUF:Q4_K_M",
        "org/m-GGUF:Q2_K",
        "org/m-GGUF",
        "no-slash:Q4_K_M",
    ],
)
def test_model_size_unknown(tmp_path, model_id):
    make_repo(tmp_path, "org/m-GGUF", {"m-Q4_K_M.gguf": 100})
    assert model_size_on_disk(model_id, tmp_path) is None


def test_model_size_missing_cache_dir(tmp_path):
    assert model_size_on_disk("org/m-GGUF:Q4_K_M", tmp_path / "nope") is None


def test_download_blobs(tmp_path):
    assert download_blobs("org/Model-GGUF:Q4_K_M", tmp_path) is None
    blobs = tmp_path / "models--org--Model-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "aaa").write_bytes(b"x" * 10)
    (blobs / "bbb.downloadInProgress").write_bytes(b"x" * 4)
    (blobs / "subdir").mkdir()
    assert download_blobs("org/Model-GGUF:Q4_K_M", tmp_path) == [
        {"oid": "aaa", "size": 10, "partial": False},
        {"oid": "bbb", "size": 4, "partial": True},
    ]


def test_download_blobs_without_blobs_directory(tmp_path):
    (tmp_path / "models--org--Model-GGUF").mkdir()
    assert download_blobs("org/Model-GGUF", tmp_path) == []
