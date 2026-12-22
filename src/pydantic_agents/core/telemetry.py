import asyncio
import json
import logging
import time
from typing import Any

import anyio

from pydantic_agents.core.limits import run_id_var
from pydantic_agents.core.utils import rotate_log

logger = logging.getLogger(__name__)

_MAX_FILE_BYTES = 50 * 1024 * 1024


class Telemetry:
    def __init__(self, log_file: str = "telemetry.jsonl"):
        self.log_file = log_file
        self._rotate_if_needed()

    def _rotate_if_needed(self):
        if rotate_log(self.log_file, _MAX_FILE_BYTES):
            logger.info("Rotated telemetry file %s", self.log_file)

    async def log_call(self, agent_name: str, duration: float, success: bool, metadata: dict[str, Any] | None = None):
        entry = {
            "timestamp": time.time(),
            "run_id": run_id_var.get() or "",
            "agent": agent_name,
            "duration_sec": duration,
            "success": success,
            "metadata": metadata or {},
        }
        line = json.dumps(entry) + "\n"
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._write_line, line)

    def _write_line(self, line: str):
        self._rotate_if_needed()
        with open(self.log_file, "a") as f:
            f.write(line)

    async def track(self, agent_name: str, func, *args, **kwargs):
        start = time.time()
        success = False
        try:
            result = await func(*args, **kwargs)
            success = True
            return result
        finally:
            duration = time.time() - start
            try:
                # Shielded: a run cancelled through an anyio cancel scope (an MCP client that disconnected or timed
                # out) would otherwise cancel this write too, and the failure would leave no trace.
                with anyio.CancelScope(shield=True), anyio.move_on_after(10):
                    await self.log_call(agent_name, duration, success)
            except Exception as e:
                logger.warning("Telemetry logging failed for %s: %s", agent_name, e)


telemetry = Telemetry()
