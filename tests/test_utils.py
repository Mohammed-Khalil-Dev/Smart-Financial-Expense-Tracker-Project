import json
from pathlib import Path
from src.utils.config_loader import (
    DEFAULT_CONFIG,
    load_config,
    sanitize_filename,
    verify_offline_mode,
)
from src.utils.logger import setup_logger


def test_tc_sys_01_config_loader_valid_and_fallback(tmp_path: Path):
    missing_cfg = load_config(str(tmp_path / "non_existent.json"))
    assert missing_cfg == DEFAULT_CONFIG

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{invalid_json: true,", encoding="utf-8")
    corrupt_cfg = load_config(str(corrupt_file))
    assert corrupt_cfg == DEFAULT_CONFIG

    valid_file = tmp_path / "valid.json"
    valid_file.write_text(
        json.dumps({"paths": {"save_to_outputs": False}, "ml": {"epochs": 100}}),
        encoding="utf-8",
    )
    valid_cfg = load_config(str(valid_file))
    assert valid_cfg["paths"]["save_to_outputs"] is False
    assert valid_cfg["paths"]["output_dir"] == "outputs"
    assert valid_cfg["ml"]["epochs"] == 100
    assert valid_cfg["ml"]["batch_size"] == 32


def test_tc_sys_02_structured_logger_creates_log_file(tmp_path: Path):
    log_path = tmp_path / "logs" / "test_app.log"
    logger = setup_logger(name="test_sfet_logger", log_file=str(log_path))
    logger.info("Test info event")
    logger.error("Test error event")

    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "INFO" in content
    assert "Test info event" in content
    assert "ERROR" in content
    assert "Test error event" in content


def test_tc_sys_03_sanitize_filename_strips_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\windows\\system32\\cmd.exe") == "cmd.exe"
    assert sanitize_filename("../exports/my report$2026!.csv") == "my_report_2026_.csv"
    assert sanitize_filename("../..") == "export.csv"
    assert sanitize_filename("") == "export.csv"


def test_tc_sys_04_verify_offline_mode():
    assert verify_offline_mode() is True
