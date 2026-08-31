"""Logging module

Provides structured logging for the processing pipeline, supporting:
- STAGE: Pipeline stage logs
- INFO: Information logs
- WARN: Warning logs
- ERROR: Error logs
Logs are recorded to both file and console output
"""
from __future__ import annotations

import json
import time
from typing import Any


def _ts() -> str:
    # Get current timestamp in format: YYYY-MM-DD HH:MM:SS
    return time.strftime("%Y-%m-%d %H:%M:%S")


class RunLogger:
    # Run logger, outputs to both file and console
    def __init__(self, path: str) -> None:
        self.path = path  # Path to log file
        self._fp = open(path, "a", encoding="utf-8")

    def close(self) -> None:
        # Close the log file
        if self._fp:
            self._fp.close()

    def _write(self, level: str, message: str, payload: dict[str, Any] | None = None) -> None:
        # Internal write method, logs to both file and console
        record = f"{_ts()} [{level}] {message}"
        if payload is not None:
            record += " | " + json.dumps(payload, ensure_ascii=False)
        self._fp.write(record + "\n")
        self._fp.flush()
        try:
            print(record, flush=True)
        except UnicodeEncodeError:
            # When stdout is redirected on Windows with a legacy console encoding
            # (e.g. GBK/cp1252), log characters may fall outside the representable
            # range. Re-print once with ASCII + replace so the run is not killed;
            # the full content has already been written to the file log.
            try:
                safe_record = record.encode("ascii", errors="replace").decode("ascii")
                print(safe_record, flush=True)
            except (OSError, UnicodeEncodeError):
                pass
        except OSError:
            # The parent process may close stdout after a command timeout while
            # the pipeline is still unwinding. File logging should continue.
            pass

    def stage(self, name: str, payload: dict[str, Any] | None = None) -> None:
        self._write("STAGE", name, payload)

    def info(self, message: str, payload: dict[str, Any] | None = None) -> None:
        self._write("INFO", message, payload)

    def warn(self, message: str, payload: dict[str, Any] | None = None) -> None:
        self._write("WARN", message, payload)

    def error(self, message: str, payload: dict[str, Any] | None = None) -> None:
        self._write("ERROR", message, payload)
