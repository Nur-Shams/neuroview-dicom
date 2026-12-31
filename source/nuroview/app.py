"""Application entry point with Windows Taskbar AppUserModelID, logo icon, and crash guard."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from nuroview import __app_name__, __version__
from nuroview.ui.icons import get_app_logo_icon
from nuroview.ui.main_window import MainWindow

logger = logging.getLogger(__name__)


def _configure_windows_taskbar_id() -> None:
    """Set explicit Windows AppUserModelID BEFORE QApplication so Taskbar shows the nuroView logo."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
                f"NurShams.nuroView.DICOM.{__version__}"
            )
        except Exception:
            pass


def _install_crash_guard(window_ref: list[MainWindow]) -> None:
    """Prevent uncaught Python exceptions inside Qt slots from silently crashing the app."""

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error("Uncaught exception:\n%s", tb_text)
        if window_ref:
            try:
                win = window_ref[0]
                win.log(f"[Recovered Error] {exc_type.__name__}: {exc_value}")
                QMessageBox.warning(
                    win,
                    "Recovered Error",
                    f"An unexpected error occurred and was safely caught:\n\n{exc_type.__name__}: {exc_value}",
                )
                return
            except Exception:
                pass
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(prog="nuroview", description=f"{__app_name__} v{__version__}")
    parser.add_argument("paths", nargs="*", help="Optional DICOM file(s) or folder(s) to open on launch")
    parser.add_argument("--demo", action="store_true", help="Launch with synthetic Philips Ingenia 3T MRI demo study")
    args, qt_args = parser.parse_known_args(argv)

    _configure_windows_taskbar_id()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(__app_name__)
    app.setApplicationDisplayName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Nur-Shams")

    logo_icon = get_app_logo_icon()
    app.setWindowIcon(logo_icon)

    win_ref: list[MainWindow] = []
    _install_crash_guard(win_ref)

    window = MainWindow()
    window.setWindowIcon(logo_icon)
    win_ref.append(window)
    window.show()

    if args.paths:
        window.load_paths(args.paths)
    elif args.demo:
        window.load_philips_demo()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
