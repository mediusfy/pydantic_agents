from unittest.mock import patch

from pydantic_agents.core.healthcheck import validate_api_keys, validate_directories


class TestValidateAPIKeys:
    def test_no_keys_returns_error(self):
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.openai_api_key = None
            mock.anthropic_api_key = None
            mock.gemini_api_key = None
            errors = validate_api_keys()
            assert any("No API keys configured" in e for e in errors)

    def test_placeholder_detected(self):
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.openai_api_key = "sk-..."
            mock.anthropic_api_key = None
            mock.gemini_api_key = None
            errors = validate_api_keys()
            assert any("placeholder" in e.lower() for e in errors)

    def test_valid_key_passes(self):
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.openai_api_key = "sk-real-key"
            mock.anthropic_api_key = None
            mock.gemini_api_key = None
            errors = validate_api_keys()
            assert len(errors) == 0


class TestValidateDirectories:
    def test_writable_directory_passes(self, tmp_path):
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.output_dir = tmp_path / "out"
            mock.checkpoint_dir = tmp_path / "ckpt"
            mock.vector_db_dir = tmp_path / "vdb"
            errors = validate_directories()
            assert len(errors) == 0

    def test_missing_directory_parent_reported(self, tmp_path):
        deep_dir = tmp_path / "does-not-exist" / "yet"
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.output_dir = deep_dir
            mock.checkpoint_dir = tmp_path / "ckpt"
            mock.vector_db_dir = tmp_path / "vdb"
            errors = validate_directories()
            assert any("does not exist or is not writable" in e for e in errors)

    def test_missing_dir_with_writable_parent_passes(self, tmp_path):
        parent = tmp_path / "exists"
        parent.mkdir()
        child = parent / "newdir"
        with patch("pydantic_agents.core.healthcheck.settings") as mock:
            mock.output_dir = child
            mock.checkpoint_dir = tmp_path / "ckpt"
            mock.vector_db_dir = tmp_path / "vdb"
            errors = validate_directories()
            assert len(errors) == 0


class TestValidateTelemetry:
    def test_no_backend_is_a_finding(self):
        from pydantic_agents.core import healthcheck

        with patch(
            "pydantic_agents.core.observability.telemetry_backend_problem",
            return_value="no telemetry backend configured: x",
        ):
            assert healthcheck.validate_telemetry() == ["no telemetry backend configured: x"]

    def test_configured_backend_is_clean(self):
        from pydantic_agents.core import healthcheck

        with (
            patch("pydantic_agents.core.observability.telemetry_backend_problem", return_value=None),
            patch("pydantic_agents.core.observability.LOGFIRE_CONFIGURE_ERROR", None),
        ):
            assert healthcheck.validate_telemetry() == []

    def test_configured_but_failed_is_a_finding(self):
        from pydantic_agents.core import healthcheck

        with (
            patch("pydantic_agents.core.observability.telemetry_backend_problem", return_value=None),
            patch("pydantic_agents.core.observability.LOGFIRE_CONFIGURE_ERROR", "Logfire configuration failed: boom"),
        ):
            (finding,) = healthcheck.validate_telemetry()
        assert "not working" in finding and "boom" in finding

    def test_startup_checks_include_telemetry(self):
        from pydantic_agents.core import healthcheck

        with (
            patch.object(healthcheck, "validate_api_keys", return_value=[]),
            patch.object(healthcheck, "validate_directories", return_value=[]),
            patch.object(healthcheck, "validate_state_backend", return_value=[]),
            patch.object(healthcheck, "validate_database", return_value=[]),
            patch.object(healthcheck, "validate_telemetry", return_value=["no telemetry backend configured"]),
        ):
            assert healthcheck.run_startup_checks() == ["no telemetry backend configured"]


class TestStateBackend:
    """validate_state_backend: the turso extra, and checkpoints on a mounted volume inside Kubernetes."""

    def test_outside_kubernetes_a_disk_backend_is_fine(self, monkeypatch, tmp_path):
        from pydantic_agents.core import healthcheck

        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        monkeypatch.setattr(healthcheck.settings, "state_backend", "disk")
        monkeypatch.setattr(healthcheck.settings, "checkpoint_dir", tmp_path)
        assert healthcheck.validate_state_backend() == []

    def test_in_kubernetes_a_checkpoint_dir_off_any_volume_is_reported(self, monkeypatch, tmp_path):
        from pydantic_agents.core import healthcheck

        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        monkeypatch.setattr(healthcheck.settings, "state_backend", "disk")
        monkeypatch.setattr(healthcheck.settings, "checkpoint_dir", tmp_path / "ckpt")
        monkeypatch.setattr(healthcheck.os.path, "ismount", lambda _p: False)
        (problem,) = healthcheck.validate_state_backend()
        assert "not on a mounted volume" in problem and "PersistentVolumeClaim" in problem

    def test_in_kubernetes_a_checkpoint_dir_under_a_mount_passes(self, monkeypatch, tmp_path):
        from pathlib import Path

        from pydantic_agents.core import healthcheck

        mount = tmp_path / "data"
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        monkeypatch.setattr(healthcheck.settings, "state_backend", "disk")
        monkeypatch.setattr(healthcheck.settings, "checkpoint_dir", mount / "checkpoints" / "x")
        monkeypatch.setattr(healthcheck.os.path, "ismount", lambda p: Path(p) == mount.resolve())
        assert healthcheck.validate_state_backend() == []
        assert healthcheck._mounted_volume((mount / "checkpoints").resolve()) == mount.resolve()

    def test_the_root_filesystem_does_not_count_as_a_volume(self, monkeypatch):
        from pathlib import Path

        from pydantic_agents.core import healthcheck

        monkeypatch.setattr(healthcheck.os.path, "ismount", lambda p: str(p) == "/")
        assert healthcheck._mounted_volume(Path("/app/.claw-checkpoints")) is None

    def test_turso_without_the_extra_is_reported(self, monkeypatch, tmp_path):
        import builtins

        from pydantic_agents.core import healthcheck

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "turso":
                raise ImportError("no turso")
            return real_import(name, *args, **kwargs)

        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        monkeypatch.setattr(healthcheck.settings, "state_backend", "turso")
        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert healthcheck.validate_state_backend() == [
            "STATE_BACKEND=turso but the 'turso' extra (pyturso) is not installed"
        ]

    def test_an_unresolvable_checkpoint_dir_is_reported(self, monkeypatch):
        from pydantic_agents.core import healthcheck

        def boom(self, *a, **k):
            raise OSError("loop")

        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        monkeypatch.setattr(healthcheck.settings, "state_backend", "disk")
        monkeypatch.setattr(healthcheck.Path, "resolve", boom)
        (problem,) = healthcheck.validate_state_backend()
        assert "loop" in problem

    def test_create_http_app_logs_checkpoint_storage_problems(self, monkeypatch, caplog):
        from pydantic_agents import mcp_server
        from pydantic_agents.core import healthcheck

        monkeypatch.setattr(healthcheck, "validate_state_backend", lambda: ["off a volume"])
        with caplog.at_level("WARNING"):
            mcp_server.create_http_app()
        assert "Checkpoint storage: off a volume" in caplog.text
