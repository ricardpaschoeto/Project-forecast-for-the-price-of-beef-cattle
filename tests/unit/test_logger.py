import logging

from data_pipeline.utils.logger import PipelineLogger


def test_pipeline_logger_writes_to_file_and_respects_level(tmp_path):
    log_path = tmp_path / "logs" / "pipeline.log"
    logger = PipelineLogger(
        name="test.pipeline.file",
        level=logging.INFO,
        log_file=log_path,
        console=False,
    )

    logger.debug("hidden")
    logger.info("started step %s", 1)
    logger.warning("warning step")

    content = log_path.read_text(encoding="utf-8")
    assert "hidden" not in content
    assert "started step 1" in content
    assert "warning step" in content


def test_pipeline_logger_does_not_duplicate_handlers(tmp_path):
    log_path = tmp_path / "pipeline.log"
    first = PipelineLogger(
        name="test.pipeline.idempotent",
        log_file=log_path,
        console=False,
    )
    second = PipelineLogger(
        name="test.pipeline.idempotent",
        log_file=log_path,
        console=False,
    )

    second.info("one message")

    content = log_path.read_text(encoding="utf-8").splitlines()
    assert len(content) == 1
    assert len(first.logger.handlers) == 1
    assert first.logger is second.logger


def test_pipeline_logger_changes_level():
    logger = PipelineLogger(
        name="test.pipeline.level",
        level=logging.WARNING,
        console=False,
    )

    logger.set_level(logging.DEBUG)

    assert logger.logger.isEnabledFor(logging.DEBUG)
