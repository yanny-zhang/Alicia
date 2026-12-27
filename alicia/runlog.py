"""One run log per output VCF, with short progress messages on stderr."""

import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager

from . import __version__


DIAGNOSTIC = re.compile(
    r"(?:^|[\s\[])(?:warn(?:ing)?|error|fatal|failed|skipping|ignoring)\b|\[[WE](?::|\])", re.I
)


def haplotag_summary(output):
    """Use the WhatsHap summary without a second pass over the BAM."""
    processed = re.search(r"Total alignments processed:\s*(\d+)", output)
    tagged = re.search(r"Alignments that could be tagged:\s*(\d+)", output)
    if not (processed and tagged):
        return "WhatsHap alignment counts unavailable"
    return f"Alignments processed: {processed[1]} | Haplotagged: {tagged[1]}"


class ToolLog:
    """Collect diagnostics locally. Only the parent writes the run log."""

    def __init__(self, report=None):
        self.messages = []
        self.report = report or self.messages.append
        self.summary = ""

    def run(self, *cmd):
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=True
        )
        for line in result.stdout.splitlines():
            if DIAGNOSTIC.search(line):
                self.report(f"{cmd[0]} | {line.strip()}")
        if cmd[0] == "whatshap":
            self.summary = haplotag_summary(result.stdout)

    @contextmanager
    def pileup_stderr(self):
        # The tensor stream already occupies stdout. Do not block it on a second pipe.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as errors:
            try:
                yield errors
            except subprocess.CalledProcessError as exc:
                errors.seek(0)
                exc.stderr = errors.read()
                raise
            errors.seek(0)
            for line in errors:
                if line.strip():
                    self.report(f"alicia_tensor | {line.strip()}")


class RunFailed(Exception):
    """The failure has already been reported to both the user and the log."""


class RunLog:
    def __init__(self, stream):
        self.stream = stream
        self.stage = "Checking inputs"
        self.variants = 0
        self.reported = set()
        self.tools = ToolLog(self.report)
        # A shell wrapper may already redirect stderr to this same .log file.
        self.echo = not os.path.samefile(stream.fileno(), 2)

    def write(self, message, *, terminal=True):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, file=self.stream, flush=True)
        if not self.echo:
            # Keep the wrapper's next write (e.g. /usr/bin/time) after ours.
            os.lseek(2, 0, os.SEEK_END)
        elif terminal:
            print(line, file=sys.stderr, flush=True)

    def select(self, chrom, mode):
        name = "Phasing" if mode == "phase" else f"Alicia-{mode.upper()}"
        self.stage = f"{chrom} | {name}"

    def report(self, message):
        line = f"{self.stage} | {message}"
        if line not in self.reported:
            self.write(line, terminal=False)
            self.reported.add(line)

    def completed(self, summary=""):
        self.write(f"{self.stage} completed" + (f" | {summary}" if summary else ""))


@contextmanager
def run_log(args, started):
    if started is None:
        started = time.monotonic()
    path = args.output.with_suffix(".log")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular log file: {path}")
    if path.exists() and any(
        src and src.exists() and path.samefile(src) for src in (args.bam, args.ref, args.bed)
    ):
        raise ValueError(f"Log path conflicts with an input: {path}")
    with path.open("a", encoding="utf-8") as stream:
        log = RunLog(stream)
        log.write(f"Alicia {__version__} | Log: {path}")
        log.write(f"Command: {shlex.join(['alicia', *sys.argv[1:]])}", terminal=False)
        log.write(f"Device: {args.device} | Workers: {args.workers} | "
                  f"Inference workers: {args.inference_workers} | Threads: {args.threads} | "
                  f"Batch size: {args.batch_size}")
        try:
            yield log
        except KeyboardInterrupt:
            log.write(f"{log.stage} interrupted")
            raise
        except Exception as exc:
            for message in getattr(exc, "tool_messages", ()):
                log.report(message)
            if isinstance(exc, subprocess.CalledProcessError):
                command = shlex.join(map(str, exc.cmd))
                log.write(f"{log.stage} | Command: {command}", terminal=False)
                for output in (exc.output, exc.stderr):
                    if output:
                        for line in output.splitlines():
                            log.write(f"{log.stage} | {exc.cmd[0]} | {line}", terminal=False)
                reason = f"{exc.cmd[0]} exited with status {exc.returncode}. See {path}"
            else:
                if not isinstance(exc, (OSError, ValueError, KeyError)):
                    traceback.print_exc(file=stream)
                reason = str(exc) or type(exc).__name__
            log.write(f"{log.stage} failed: {reason}")
            raise RunFailed from exc
        elapsed = round(time.monotonic() - started)
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        log.write(f"Completed in {hours:02d}:{minutes:02d}:{seconds:02d} | "
                  f"Variants: {log.variants} | Output: {args.output}")
