"""PNG export module

Uses the DrawIO CLI to export a .drawio file as a PNG image.
Detects the DrawIO executable on macOS and other platforms.
"""
import os
import shlex
import shutil
import subprocess
import tempfile

from vista.util.log import RunLogger


def export_png(drawio_path: str, png_path: str, logger: RunLogger, drawio_cli: str = "drawio") -> bool:
    # Export the .drawio file to PNG with the DrawIO CLI
    # Auto-detect the DrawIO application on each platform
    resolved_cli = None
    if os.sep in drawio_cli:
        if os.path.exists(drawio_cli):
            resolved_cli = drawio_cli
    else:
        resolved_cli = shutil.which(drawio_cli)

    if not resolved_cli:
        # Try the per-platform default install locations for DrawIO
        fallback_paths = [
            "/Applications/draw.io.app/Contents/MacOS/draw.io",  # macOS
            "C:\\Program Files\\DrawIO\\draw.io.exe",  # Windows (correct case)
            "C:\\Program Files\\draw.io\\draw.io.exe",  # Windows standard install
            "C:\\Program Files (x86)\\draw.io\\draw.io.exe",  # Windows 32-bit
        ]
        for fallback in fallback_paths:
            if os.path.exists(fallback):
                resolved_cli = fallback
                break
        # If still not found, try common system paths
        if not resolved_cli:
            for cmd in ["drawio", "drawio.exe", "draw.io", "draw.io.exe"]:
                found = shutil.which(cmd)
                if found:
                    resolved_cli = found
                    break

    # Check whether the CLI is available
    if not resolved_cli:
        logger.warn("drawio CLI not found; skip PNG export")
        return False

    # Windows vs Unix/macOS command execution
    if os.name == 'nt':  # Windows
        cmd_args = [
            resolved_cli, "--export", "--format", "png", "--output",
            png_path, drawio_path
        ]
        try:
            result = subprocess.run(
                cmd_args,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError:
            logger.warn("drawio CLI execution failed; skip PNG export")
            return False
    else:  # Unix/macOS
        cmd_args = [
            resolved_cli, "--export", "--format", "png", "--output",
            png_path, drawio_path
        ]
        result = None
        try:
            # Prefer executing the drawio CLI directly to avoid depending on the
            # user's shell startup configuration
            result = subprocess.run(
                cmd_args,
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            # If direct execution fails (e.g., drawio is only reachable via a login
            # shell's PATH), fall back to wrapping it in an interactive shell
            shell = os.environ.get("SHELL", "/bin/zsh")
            shell_command = (
                f"{shlex.quote(resolved_cli)} --export --format png --output "
                f"{shlex.quote(png_path)} {shlex.quote(drawio_path)}"
            )
            try:
                with tempfile.TemporaryDirectory() as zsh_home:
                    zshrc_path = os.path.join(zsh_home, ".zshrc")
                    with open(zshrc_path, "w", encoding="utf-8") as handle:
                        handle.write("")
                    env = os.environ.copy()
                    env["ZDOTDIR"] = zsh_home
                    result = subprocess.run(
                        [shell, "-ic", shell_command],
                        check=False,
                        capture_output=True,
                        text=True,
                        env=env,
                    )
            except FileNotFoundError:
                logger.warn("drawio CLI not found; skip PNG export")
                return False

    if result.returncode != 0:
        logger.warn(
            "drawio CLI failed",
            {
                "returncode": result.returncode,
                "stderr": result.stderr.strip(),
            },
        )
        return False

    logger.info("PNG export completed", {"png_path": png_path})
    return True
