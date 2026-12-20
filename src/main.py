"""
entro — desktop app.

Pick the sheets for one day, type that day's date, get a workbook named after
it. The OCR runs in a worker thread (a 2400px page through Tesseract takes
seconds) and talks to the UI through a queue, because Tk widgets may only be
touched from the main thread.

    python src/main.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from datetime import date as date_cls
from tkinter import filedialog, messagebox

import customtkinter as ctk

# Running "python src/main.py" puts src/ on sys.path, not the project root, so
# the absolute "src.*" imports below would fail. Make the entry point work
# either way: as a script, or as "python -m src.main".
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.excel import generate_excel_from_json
from src.service import create_json_from_images, validate_date

IMAGE_TYPES = [("Sheet images", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*")]
POLL_MS = 100


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #

def app_dir() -> str:
    """Where to put output: next to the .exe once frozen, else the project root."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def configure_tesseract() -> str | None:
    """Point pytesseract at the engine. Returns an error message, or None.

    Tesseract is a separate binary that pip cannot install and PyInstaller
    cannot bundle, so on a fresh Windows machine it is the first thing to go
    wrong. Fail here with something actionable rather than deep inside OCR.
    """
    import shutil

    import pytesseract

    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return None
    return ("Tesseract OCR was not found.\n\n"
            "Install it, then either add it to PATH or set the TESSERACT_CMD "
            "environment variable to the full path of tesseract.exe.")


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #

def run_extraction(paths: list[str], date: str, customers: list[str] | None,
                   out_dir: str, events: queue.Queue) -> None:
    """Thread body. Never touches a widget — it only posts to ``events``."""
    try:
        events.put(("status", f"Reading {len(paths)} "
                              f"sheet{'s' if len(paths) != 1 else ''}…"))
        data = create_json_from_images(paths, date,
                                       known_customers=customers,
                                       include_warnings=True,
                                       labels=[os.path.basename(p) for p in paths])
        events.put(("status", "Writing the workbook…"))
        excel_path = generate_excel_from_json(data, out_dir)
        events.put(("done", (data, excel_path)))
    except ValueError as e:
        # expected: bad date, nothing readable on any sheet
        events.put(("failed", str(e)))
    except Exception:
        events.put(("failed", traceback.format_exc(limit=3)))


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("entro — sales sheets to Excel")
        self.geometry("780x680")
        self.minsize(680, 600)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        self.paths: list[str] = []
        self.events: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_excel: str | None = None

        self._build()
        self._refresh_files()

        if (problem := configure_tesseract()):
            self._log(problem)
            self.run_button.configure(state="disabled")

    # -- construction ------------------------------------------------------ #

    def _build(self) -> None:
        header = ctk.CTkLabel(self, text="Sales sheets → Excel",
                              font=("Arial", 22, "bold"))
        header.grid(row=0, column=0, padx=24, pady=(20, 4), sticky="w")
        ctk.CTkLabel(self, text="One date, one workbook. Add every sheet for "
                                "that day.", text_color="gray60"
                     ).grid(row=1, column=0, padx=24, pady=(0, 14), sticky="w")

        form = ctk.CTkFrame(self)
        form.grid(row=2, column=0, padx=24, pady=(0, 14), sticky="ew")
        form.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(form, text="Date").grid(row=0, column=0, padx=(16, 10),
                                            pady=(16, 6), sticky="w")
        self.date_entry = ctk.CTkEntry(form, placeholder_text="DD-MM-YYYY")
        self.date_entry.insert(0, date_cls.today().strftime("%d-%m-%Y"))
        self.date_entry.grid(row=0, column=1, padx=(0, 16), pady=(16, 6), sticky="ew")

        ctk.CTkLabel(form, text="Customers").grid(row=1, column=0, padx=(16, 10),
                                                  pady=6, sticky="w")
        self.customers_entry = ctk.CTkEntry(
            form, placeholder_text="optional — comma separated, corrects misread names")
        self.customers_entry.grid(row=1, column=1, padx=(0, 16), pady=6, sticky="ew")

        ctk.CTkLabel(form, text="Save to").grid(row=2, column=0, padx=(16, 10),
                                                pady=(6, 16), sticky="w")
        out_row = ctk.CTkFrame(form, fg_color="transparent")
        out_row.grid(row=2, column=1, padx=(0, 16), pady=(6, 16), sticky="ew")
        out_row.grid_columnconfigure(0, weight=1)
        self.out_entry = ctk.CTkEntry(out_row)
        self.out_entry.insert(0, os.path.join(app_dir(), "output"))
        self.out_entry.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(out_row, text="Browse", width=80, command=self._pick_out_dir
                      ).grid(row=0, column=1, padx=(8, 0))

        files = ctk.CTkFrame(self)
        files.grid(row=3, column=0, padx=24, pady=(0, 14), sticky="nsew")
        files.grid_columnconfigure(0, weight=1)
        files.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(files, fg_color="transparent")
        bar.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self.files_label = ctk.CTkLabel(bar, text="Sheets", anchor="w")
        self.files_label.grid(row=0, column=0, sticky="w")
        ctk.CTkButton(bar, text="Add images", width=110, command=self._add_files
                      ).grid(row=0, column=1, padx=(8, 0))
        ctk.CTkButton(bar, text="Clear", width=70, fg_color="gray30",
                      hover_color="gray25", command=self._clear_files
                      ).grid(row=0, column=2, padx=(8, 0))

        self.files_frame = ctk.CTkScrollableFrame(files, fg_color="transparent")
        self.files_frame.grid(row=1, column=0, padx=16, pady=(0, 14), sticky="nsew")
        self.files_frame.grid_columnconfigure(0, weight=1)

        self.run_button = ctk.CTkButton(self, text="Generate Excel", height=44,
                                        corner_radius=10,
                                        font=("Arial", 15, "bold"),
                                        command=self._start)
        self.run_button.grid(row=4, column=0, padx=24, pady=(0, 10), sticky="ew")

        self.progress = ctk.CTkProgressBar(self, mode="indeterminate", height=6)
        self.status = ctk.CTkLabel(self, text="", text_color="gray60", anchor="w")
        self.status.grid(row=6, column=0, padx=24, sticky="ew")

        self.log = ctk.CTkTextbox(self, height=150, wrap="word")
        self.log.grid(row=7, column=0, padx=24, pady=(8, 10), sticky="ew")
        self.log.configure(state="disabled")

        self.open_button = ctk.CTkButton(self, text="Open output folder",
                                         fg_color="gray30", hover_color="gray25",
                                         command=self._open_output)

    # -- file list --------------------------------------------------------- #

    def _add_files(self) -> None:
        chosen = filedialog.askopenfilenames(title="Select the sheets for this date",
                                             filetypes=IMAGE_TYPES)
        added = [p for p in chosen if p not in self.paths]
        self.paths.extend(added)
        if len(added) < len(chosen):
            self._log(f"{len(chosen) - len(added)} already in the list, skipped.")
        self._refresh_files()

    def _clear_files(self) -> None:
        self.paths.clear()
        self._refresh_files()

    def _remove(self, path: str) -> None:
        self.paths.remove(path)
        self._refresh_files()

    def _refresh_files(self) -> None:
        for child in self.files_frame.winfo_children():
            child.destroy()

        n = len(self.paths)
        self.files_label.configure(
            text=f"Sheets — {n} selected" if n else "Sheets — none selected yet")
        self.run_button.configure(state="normal" if n else "disabled")

        if not n:
            ctk.CTkLabel(self.files_frame, text="No images yet.",
                         text_color="gray50").grid(row=0, column=0, pady=16)
            return

        for i, path in enumerate(self.paths):
            row = ctk.CTkFrame(self.files_frame)
            row.grid(row=i, column=0, pady=3, sticky="ew")
            row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(row, text=f"{i + 1}.", width=26, text_color="gray60"
                         ).grid(row=0, column=0, padx=(10, 0), pady=6)
            ctk.CTkLabel(row, text=os.path.basename(path), anchor="w"
                         ).grid(row=0, column=1, padx=6, pady=6, sticky="ew")
            ctk.CTkButton(row, text="✕", width=30, fg_color="transparent",
                          hover_color="gray30",
                          command=lambda p=path: self._remove(p)
                          ).grid(row=0, column=2, padx=(0, 8))

    def _pick_out_dir(self) -> None:
        if (chosen := filedialog.askdirectory(title="Where should the workbook go?")):
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, chosen)

    # -- logging ----------------------------------------------------------- #

    def _log(self, text: str, clear: bool = False) -> None:
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    # -- run --------------------------------------------------------------- #

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        if not self.paths:
            messagebox.showinfo("Nothing to read", "Add at least one sheet image.")
            return

        raw_date = self.date_entry.get().strip()
        try:
            date = validate_date(raw_date)
        except ValueError as e:
            messagebox.showerror("Check the date", str(e))
            self.date_entry.focus_set()
            return

        out_dir = self.out_entry.get().strip() or os.path.join(app_dir(), "output")
        customers = [c.strip() for c in self.customers_entry.get().split(",")
                     if c.strip()] or None

        missing = [p for p in self.paths if not os.path.exists(p)]
        if missing:
            messagebox.showerror(
                "Missing files",
                "These are no longer on disk:\n\n"
                + "\n".join(os.path.basename(p) for p in missing))
            return

        self._set_busy(True)
        self._log(f"{date} — {len(self.paths)} sheet(s)", clear=True)
        self.worker = threading.Thread(
            target=run_extraction,
            args=(list(self.paths), date, customers, out_dir, self.events),
            daemon=True)
        self.worker.start()
        self.after(POLL_MS, self._drain)

    def _set_busy(self, busy: bool) -> None:
        self.run_button.configure(state="disabled" if busy else "normal",
                                  text="Working…" if busy else "Generate Excel")
        if busy:
            self.open_button.grid_forget()
            self.progress.grid(row=5, column=0, padx=24, pady=(4, 0), sticky="ew")
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.grid_forget()

    def _drain(self) -> None:
        """Pump the worker's queue on the Tk thread."""
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "status":
                    self.status.configure(text=payload)
                elif kind == "done":
                    self._finish(*payload)
                    return
                elif kind == "failed":
                    self._set_busy(False)
                    self.status.configure(text="Nothing was written.")
                    self._log(payload)
                    messagebox.showerror("Could not finish", payload.strip()
                                         .splitlines()[-1])
                    return
        except queue.Empty:
            pass

        if self.worker and self.worker.is_alive():
            self.after(POLL_MS, self._drain)
        elif not self.events.empty():
            self.after(POLL_MS, self._drain)        # thread ended, queue not read yet
        else:
            # Thread died without posting a result (should not happen); do not
            # leave the UI stuck on "Working...".
            self._set_busy(False)
            self.status.configure(text="Stopped unexpectedly.")

    def _finish(self, data: dict, excel_path: str) -> None:
        self._set_busy(False)
        self.last_excel = excel_path
        records = data["date"]
        errors = data.get("errors") or []
        warnings = data.get("warnings") or []

        self.status.configure(text=f"Saved {os.path.basename(excel_path)}")
        self._log(f"{len(records)} record(s) written to {excel_path}")

        # A skipped sheet is a day's records going missing. Say so loudly.
        if errors:
            self._log("")
            self._log(f"{len(errors)} sheet(s) could NOT be read and are not in "
                      f"the workbook:")
            for err in errors:
                self._log(f"  • {err['source']}: {err['error']}")

        if warnings:
            self._log("")
            self._log(f"{len(warnings)} row(s) need checking — see the "
                      f"'Check these' sheet in the workbook.")

        self.open_button.grid(row=8, column=0, padx=24, pady=(0, 16), sticky="ew")

        if errors:
            messagebox.showwarning(
                "Some sheets were skipped",
                f"{len(records)} record(s) were saved, but {len(errors)} "
                f"sheet(s) could not be read and are missing from the "
                f"workbook.\n\nSee the list in the app window.")
        else:
            messagebox.showinfo(
                "Done",
                f"{len(records)} record(s) saved to\n{excel_path}"
                + (f"\n\n{len(warnings)} row(s) need checking — see the "
                   f"'Check these' sheet." if warnings else ""))

    def _open_output(self) -> None:
        target = os.path.dirname(self.last_excel) if self.last_excel \
            else self.out_entry.get().strip()
        if not target or not os.path.isdir(target):
            return
        if sys.platform == "win32":
            os.startfile(target)                                  # noqa: S606
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", target])
        else:
            import subprocess
            subprocess.Popen(["xdg-open", target])


def launch() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    App().mainloop()


if __name__ == "__main__":
    launch()
