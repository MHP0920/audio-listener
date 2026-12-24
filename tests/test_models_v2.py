"""Model registry, per-device defaults, offline resolution and installer tests."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from audio_whisper import models


def make_model(root: Path, name: str = "small") -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.bin").write_bytes(b"fake-weights")
    (path / "config.json").write_text("{}")
    return path


def test_registry_aliases_and_default():
    assert models.DEFAULT_MODEL == "deepdml/faster-whisper-large-v3-turbo-ct2"
    assert models.get_spec("turbo").name == "large-v3-turbo"
    assert models.get_spec("large-v3-turbo").repo_id == models.DEFAULT_MODEL
    assert models.get_spec("LARGE").name == "large-v3"
    assert models.get_spec("phowhisper").name == "phowhisper-small"
    assert models.get_spec("nope") is None
    assert {"small", "base", "tiny"} <= set(models.MODEL_NAMES)
    # The installer passes repo_id to huggingface_hub; bare CT2 names are not
    # Hugging Face repositories.
    for spec in models.list_models():
        if spec.ct2:
            assert "/" in spec.repo_id, spec


@pytest.mark.parametrize(
    "device, expected_model, expected_compute",
    [
        (models.DeviceInfo("cuda", "GTX 1650 Ti", 4096, 12, 16000, True), "large-v3-turbo", "int8_float16"),
        (models.DeviceInfo("cuda", "GTX 1050", 2500, 8, 16000, True), "small", "int8_float16"),
        (models.DeviceInfo("cuda", "MX150", 1500, 8, 8000, True), "base", "int8_float16"),
        (models.DeviceInfo("cpu", "CPU", 0, 8, 16000, False), "small", "int8"),
        (models.DeviceInfo("cpu", "CPU", 0, 2, 4000, False), "base", "int8"),
    ],
)
def test_per_device_defaults(device, expected_model, expected_compute):
    selection = models.select_default_model(device)
    assert selection.model == expected_model
    assert selection.compute_type == expected_compute
    assert selection.device == device.device
    assert selection.reason


def test_cuda_4gb_fallback_chain_is_small_cpu_last():
    selection = models.select_default_model(
        models.DeviceInfo("cuda", "GTX 1650 Ti", 4096, 12, 16000, True)
    )
    assert ("small", "int8", "cpu") in selection.fallback_chain
    assert selection.repo_id == models.DEFAULT_MODEL


def test_models_root_env_override(tmp_path):
    assert models.models_root({"AUDIO_WHISPER_MODELS": str(tmp_path)}) == tmp_path
    root = models.models_root({"XDG_DATA_HOME": str(tmp_path)})
    assert str(root).startswith(str(tmp_path))


def test_resolve_prefers_bundled_then_user(tmp_path):
    bundled = tmp_path / "bundled"
    user = tmp_path / "user"
    make_model(bundled)
    make_model(user)
    location = models.resolve_model(
        "small", root=user, bundled=[bundled], env={}
    )
    assert location.installed is True
    assert location.bundled is True
    assert location.source == "bundled"
    assert location.local_path == bundled / "small"

    (bundled / "small" / "model.bin").unlink()
    (bundled / "small" / "config.json").unlink()
    (bundled / "small").rmdir()
    user_location = models.resolve_model("small", root=user, bundled=[bundled], env={})
    assert user_location.source == "user"
    assert user_location.local_path == user / "small"


def test_resolve_env_bundled_roots(tmp_path, monkeypatch):
    bundled = tmp_path / "opt-models"
    make_model(bundled, "base")
    monkeypatch.setenv("AUDIO_WHISPER_BUNDLED_MODELS", str(bundled))
    location = models.resolve_model("base", root=tmp_path / "user")
    assert location.installed and location.bundled
    assert location.source == "bundled"


def test_resolve_missing_never_downloads(tmp_path):
    location = models.resolve_model(
        "large-v3-turbo", root=tmp_path / "user", bundled=[tmp_path / "none"], env={}
    )
    assert location.installed is False
    assert location.local_path is None
    assert location.source == "missing"


def test_explicit_local_path_is_accepted(tmp_path):
    path = make_model(tmp_path, "my-ct2")
    location = models.resolve_model(str(path), env={})
    assert location.installed and location.local_path == path
    assert location.source == "path"


def test_install_model_with_fake_downloader_reports_progress(tmp_path):
    progress: list[tuple[int, int]] = []

    def downloader(spec, destination, callback, cancel):
        assert spec.name == "small"
        (destination / "model.bin").write_bytes(b"x" * 10)
        (destination / "config.json").write_text("{}")
        callback(5, 10)
        callback(10, 10)

    result = models.install_model(
        "small",
        root=tmp_path,
        progress=lambda done, total: progress.append((done, total)),
        downloader=downloader,
        env={},
    )
    assert result == tmp_path / "small"
    assert (result / "model.bin").is_file()
    assert progress[0] == (0, models.MODEL_REGISTRY["small"].approx_bytes)
    assert progress[-1] == (models.MODEL_REGISTRY["small"].approx_bytes,) * 2


def test_install_model_cancel_removes_partial(tmp_path):
    cancel = threading.Event()
    cancel.set()
    called = {"downloader": False}

    def downloader(*args):
        called["downloader"] = True

    with pytest.raises(models.DownloadCancelled):
        models.install_model(
            "small", root=tmp_path, cancel=cancel, downloader=downloader, env={}
        )
    assert called["downloader"] is False
    assert not (tmp_path / "small").exists()
    assert not list(tmp_path.glob(".*.partial"))


def test_install_model_downloader_cancel_cleans_up(tmp_path):
    cancel = threading.Event()

    def downloader(spec, destination, callback, cancel_event):
        (destination / "model.bin").write_bytes(b"partial")
        cancel_event.set()
        raise models.DownloadCancelled("cancelled")

    with pytest.raises(models.DownloadCancelled):
        models.install_model(
            "small", root=tmp_path, cancel=cancel, downloader=downloader, env={}
        )
    assert not (tmp_path / "small").exists()
    assert not (tmp_path / ".small.partial").exists()


def test_install_existing_model_does_not_download(tmp_path):
    make_model(tmp_path, "small")
    called = {"downloader": False}

    def downloader(*args):
        called["downloader"] = True

    result = models.install_model("small", root=tmp_path, downloader=downloader, env={})
    assert result == tmp_path / "small"
    assert called["downloader"] is False


def test_unknown_model_and_non_ct2_are_rejected(tmp_path):
    with pytest.raises(models.ModelInstallError, match="Unknown model"):
        models.install_model("nope", root=tmp_path, env={})
    with pytest.raises(models.ModelInstallError, match="Transformers checkpoint"):
        models.install_model("phowhisper-small", root=tmp_path, env={})


def test_verify_model(tmp_path):
    assert models.verify_model("small", root=tmp_path) == ["model.bin", "config.json"]
    make_model(tmp_path)
    assert models.verify_model("small", root=tmp_path) == []


def test_cli_help_list_recommend_verify(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        models.cli(["--help"])
    assert error.value.code == 0
    capsys.readouterr()
    assert models.cli(["list"]) == 0
    assert "large-v3-turbo" in capsys.readouterr().out
    assert models.cli(["recommend"]) == 0
    assert "Model:" in capsys.readouterr().out
    assert models.cli(["verify", "small", "--models-dir", str(tmp_path)]) == 1
    make_model(tmp_path)
    assert models.cli(["verify", "small", "--models-dir", str(tmp_path)]) == 0


def test_default_downloader_reports_bytes_without_network(tmp_path, monkeypatch):
    """Mock huggingface_hub itself: verify byte progress and file layout."""
    import sys
    import types

    files = {
        "model.bin": b"x" * 1000,
        "config.json": b"{}",
        "tokenizer.json": b"{}",
        "README.md": b"readme",
    }

    class Sibling:
        def __init__(self, name, size):
            self.rfilename = name
            self.size = size

    class FakeApi:
        def model_info(self, repo_id, files_metadata=False):
            assert repo_id == "Systran/faster-whisper-small"
            assert files_metadata is True
            return types.SimpleNamespace(
                siblings=[Sibling(name, len(data)) for name, data in files.items()]
            )

    class FakeTqdm:
        def __init__(self, *args, **kwargs):
            self.n = 0
            self.total = kwargs.get("total", 0)
            self.unit = kwargs.get("unit", "B")

        def update(self, n=1):
            self.n += n
            return True

        def close(self):
            pass

    def fake_download(repo_id, filename, local_dir, tqdm_class):
        data = files[filename]
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        bar = tqdm_class(total=len(data), unit="B")
        bar.update(len(data))
        bar.close()
        return str(target)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeApi
    fake_hub.hf_hub_download = fake_download
    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = FakeTqdm
    fake_tqdm_auto = types.ModuleType("tqdm.auto")
    fake_tqdm_auto.tqdm = FakeTqdm
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.setitem(sys.modules, "tqdm.auto", fake_tqdm_auto)

    updates: list[tuple[int, int]] = []
    path = models.install_model(
        "small", root=tmp_path, progress=lambda d, t: updates.append((d, t)), env={}
    )
    assert (path / "model.bin").read_bytes() == files["model.bin"]
    assert updates[0][0] == 0
    assert updates[-1][0] == updates[-1][1]
    assert any(done > 0 for done, _total in updates)
    # Progress must be monotonic in bytes.
    assert all(b[0] >= a[0] for a, b in zip(updates, updates[1:]))
