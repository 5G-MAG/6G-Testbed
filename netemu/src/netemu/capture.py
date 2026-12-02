"""
L3/L4 packet capture via tcpdump.

Writes libpcap files alongside a JSON metadata sidecar recording the
interface, BPF filter, and start/end wall-clock times, so a capture can
later be correlated with whatever the caller was doing while it ran.

This is the write side of :mod:`netemu.pcap`, which reads the resulting
files back and derives metrics. Capturing on the same interface that
:class:`~netemu.emulator.NetworkEmulator` shapes yields packet traces of
traffic as it appears under the emulated profile.

tcpdump is invoked through ``sudo``; see the sudoers guidance in the README.
For L7 (decrypted HTTP) capture, use a TLS-terminating proxy such as
mitmproxy instead, that is outside netemu's scope.
"""

import json
import logging
import os
import re
import shlex
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# tcpdump ring buffer (-B) when the caller does not ask for another size.
DEFAULT_BUFFER_KIB = 16384


class CaptureController:
    """
    Controls packet capture for traffic analysis.

    Uses tcpdump for L3/L4 capture. Can be used directly::

        cap = CaptureController(interface="eth0", capture_dir="captures")
        cap.start(filename="run.pcap", filter_expr="port 443")
        ...
        pcap_path = cap.stop()

    or as a context manager via :func:`capture_to`, which stops the capture
    even if the body raises.
    """

    def __init__(
        self,
        interface: str = "eth0",
        capture_dir: str = "captures"
    ):
        """
        Initialize the capture controller.

        Args:
            interface: Network interface to capture on
            capture_dir: Directory to store capture files
        """
        self.interface = interface
        self.capture_dir = Path(capture_dir)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self._process: Optional[subprocess.Popen] = None
        self._current_file: Optional[Path] = None
        self._metadata: dict = {}
        # tcpdump's own exit summary, parsed on stop(); keys that tcpdump did
        # not print stay absent: captured, received_by_filter,
        # received_by_kernel, dropped_by_kernel, dropped_by_tcpdump.
        self.stats: dict = {}

    def start(
        self,
        filename: Optional[str] = None,
        filter_expr: Optional[str] = None,
        metadata: Optional[dict] = None,
        buffer_kib: Optional[int] = None,
    ) -> Optional[Path]:
        """
        Start packet capture.

        Args:
            filename: Output filename (auto-generated if not provided)
            filter_expr: BPF filter expression (e.g., "port 443")
            metadata: Extra fields for the metadata sidecar
            buffer_kib: Capture ring buffer in KiB (tcpdump -B); None uses
                DEFAULT_BUFFER_KIB (16 MiB). Loopback bursts of 64 KB GSO
                super-packets can overflow even that and the kernel then
                silently drops frames; 262144 (256 MB) avoids it.

        Returns:
            Path to the capture file, or None if failed
        """
        if self._process is not None:
            logger.warning("Capture already in progress")
            return self._current_file

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.pcap"

        self._current_file = self.capture_dir / filename
        self.stats = {}
        buffer = int(buffer_kib) if buffer_kib else DEFAULT_BUFFER_KIB

        cmd = [
            "sudo", "tcpdump",
            "-i", self.interface,
            "-w", str(self._current_file),
            "-n", "-s", "0",  # Numeric addresses, full packets.
            "-B", str(buffer),  # Default 16 MiB, for large media transfers.
            "-U",  # Packet-buffered output
            "--immediate-mode",  # Flush kernel batches for short final transfers.
        ]

        if filter_expr:
            cmd.extend(shlex.split(filter_expr))

        try:
            logger.info(f"Starting capture: {' '.join(cmd)}")
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "LC_ALL": "C"},
            )
            self._metadata = {
                "schema_version": 1,
                "pcap_file": self._current_file.name,
                "interface": self.interface,
                "filter": filter_expr or "",
                "capture_mode": "immediate",
                "buffer_kib": buffer,
                "t_start": time.time(),
                **(metadata or {}),
            }
            # Popen success only means sudo/tcpdump was exec'd. Detect bad
            # interfaces, permissions, and invalid BPF before scenarios run.
            time.sleep(0.25)
            if self._process.poll() is not None:
                stderr = self._process.stderr.read().decode(errors="replace")
                logger.error("tcpdump exited during startup: %s", stderr.strip())
                self._process = None
                self._current_file = None
                self._metadata = {}
                return None
            return self._current_file

        except Exception as e:
            logger.error(f"Failed to start capture: {e}")
            self._process = None
            self._current_file = None
            return None

    def stop(self) -> Optional[Path]:
        """
        Stop packet capture.

        Returns:
            Path to the capture file, or None if no capture was running
        """
        if self._process is None:
            logger.warning("No capture in progress")
            return None

        try:
            self._process.terminate()
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        except Exception as e:
            logger.error(f"Error stopping capture: {e}")

        result = self._current_file
        return_code = self._process.returncode
        stderr = self._process.stderr.read().decode(errors="replace") if self._process.stderr else ""
        # Missing counters remain unavailable. They must never imply zero loss.
        capture_stats = {}
        for key, label in (("packets_captured", "packets captured"),
                           ("packets_received_by_filter", "packets received by filter"),
                           ("packets_dropped_by_kernel", "packets dropped by kernel")):
            match = re.search(r"(?m)^\s*(\d+) " + label + r"\s*$", stderr)
            capture_stats[key] = int(match.group(1)) if match else None
        self._metadata["capture_stats"] = capture_stats
        # The same summary as a dict for callers that read it directly
        # (run_qwen36_matrix.py): lines tcpdump did not print stay absent.
        self.stats = self._parse_tcpdump_summary(stderr)
        dropped = (self.stats.get("dropped_by_kernel") or 0) \
            + (self.stats.get("dropped_by_tcpdump") or 0)
        if dropped:
            logger.error(
                "tcpdump dropped %d packets (kernel=%s, tcpdump=%s); pcap byte "
                "counts are undercounts. Raise the buffer (start(buffer_kib=...)) "
                "or sysctl net.core.rmem_max.",
                dropped, self.stats.get("dropped_by_kernel"),
                self.stats.get("dropped_by_tcpdump"))
        self._process = None
        self._current_file = None
        if return_code not in (0, -15):
            logger.error("tcpdump stopped with exit code %s", return_code)
            return None
        if result is None or not result.exists() or result.stat().st_size < 24:
            logger.error("Capture did not produce a valid pcap header: %s", result)
            return None
        self._metadata["t_end"] = time.time()
        self._metadata["size_bytes"] = result.stat().st_size
        sidecar = result.with_suffix(result.suffix + ".metadata.json")
        sidecar.write_text(json.dumps(self._metadata, indent=2))
        try:
            os.chmod(sidecar, 0o600)
        except OSError:
            pass
        self._metadata = {}

        logger.info(f"Capture stopped: {result}")
        return result

    @staticmethod
    def _parse_tcpdump_summary(stderr_text: str) -> dict:
        """Parse tcpdump's exit summary; lines it did not print stay absent."""
        stats: dict = {}
        patterns = {
            "captured": r"(\d+)\s+packets\s+captured",
            "received_by_filter": r"(\d+)\s+packets\s+received\s+by\s+filter",
            "received_by_kernel": r"(\d+)\s+packets\s+received\s+by\s+kernel",
            "dropped_by_kernel": r"(\d+)\s+packets\s+dropped\s+by\s+kernel",
            "dropped_by_tcpdump": r"(\d+)\s+packets\s+dropped\s+by\s+tcpdump",
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, stderr_text or "")
            if match:
                stats[key] = int(match.group(1))
        return stats

    def is_running(self) -> bool:
        """Check if capture is running."""
        if self._process is None:
            return False
        return self._process.poll() is None

    def get_capture_stats(self, pcap_file: Path) -> dict:
        """
        Get basic statistics from a capture file.

        Args:
            pcap_file: Path to pcap file

        Returns:
            Dictionary with capture statistics
        """
        try:
            # Use capinfos if available
            result = subprocess.run(
                ["capinfos", "-c", "-s", "-u", str(pcap_file)],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0:
                stats = {}
                for line in result.stdout.split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        stats[key.strip()] = value.strip()
                return stats

        except FileNotFoundError:
            logger.debug("capinfos not available")
        except Exception as e:
            logger.error(f"Error getting capture stats: {e}")

        # Fallback: just return file size
        if pcap_file.exists():
            return {
                "file": str(pcap_file),
                "size_bytes": pcap_file.stat().st_size
            }

        return {}


@contextmanager
def capture_to(
    pcap_file: str,
    interface: str = "eth0",
    filter_expr: Optional[str] = None,
    metadata: Optional[dict] = None,
):
    """
    Capture to ``pcap_file`` for the duration of the ``with`` block.

    Yields the :class:`CaptureController` so the body can query it, and
    stops the capture on exit even if the body raises::

        from netemu import NetworkEmulator, capture_to, analyze_pcap

        with NetworkEmulator(interface="eth0") as emu:
            emu.apply_profile("cell_edge")
            with capture_to("run.pcap", interface="eth0", filter_expr="port 443"):
                run_workload()

        metrics = analyze_pcap("run.pcap")

    Args:
        pcap_file: Output path for the capture.
        interface: Interface to capture on.
        filter_expr: BPF filter expression (e.g. ``"port 443"``).
        metadata: Extra fields to merge into the ``.metadata.json`` sidecar.
    """
    path = Path(pcap_file)
    controller = CaptureController(
        interface=interface, capture_dir=str(path.parent or ".")
    )
    controller.start(filename=path.name, filter_expr=filter_expr, metadata=metadata)
    try:
        yield controller
    finally:
        controller.stop()


# Convenience functions
def start_capture(
    pcap_file: str,
    interface: str = "eth0",
    filter_expr: Optional[str] = None
) -> Optional[subprocess.Popen]:
    """Start a simple tcpdump capture."""
    cmd = ["sudo", "tcpdump", "-i", interface, "-w", pcap_file, "-U"]
    if filter_expr:
        cmd.extend(shlex.split(filter_expr))

    try:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        logger.error(f"Failed to start capture: {e}")
        return None


def stop_capture(proc: subprocess.Popen) -> None:
    """Stop a tcpdump capture."""
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
