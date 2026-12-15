from pathlib import Path
import shutil
import subprocess

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from rich.text import Text
from rich.text import Span

from textual.widgets import (
    Header, Footer, Static, ProgressBar,
    Input, Button, Select
)

from geneweaver.streaming_aligner import find_off_targets_streaming


def cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


class GeneWeaverDashboard(App):
    """Interactive GeneWeaver alignment dashboard."""

    CSS = """
    Screen {
        background: #101820;
    }

    #title {
        color: #00e5ff;
        text-style: bold;
        text-align: center;
        padding: 1;
    }

    .panel {
        border: round #00a6a6;
        padding: 1;
        margin: 1;
        height: auto;
    }

    .heading {
        color: #00e5ff;
        text-style: bold;
    }

    Input, Select {
        margin: 1;
    }

    Button {
        margin: 1;
    }

    #status {
        color: #00ff88;
    }

    #results {
        height: 12;
        overflow-y: auto;
    }
    """

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(
            "GENEWEAVER | GPU-ACCELERATED CRISPR ALIGNMENT",
            id="title",
        )

        with Vertical(classes="panel"):
            yield Static("ALIGNMENT CONFIGURATION", classes="heading")
            yield Static("FASTA file path")
            yield Input(placeholder="C:\\data\\reference.fasta", id="file")
            yield Static("Guide RNA sequence")
            yield Input(placeholder="ACGTACGT...", id="guide")
            yield Static("Maximum mismatches")
            yield Input(value="3", id="mismatches")
            yield Static("Execution engine")
            yield Select(
                [
                    ("Automatic", "auto"),
                    ("CPU streaming", "cpu"),
                    ("GPU streaming", "gpu"),
                ],
                value="auto",
                id="engine",
                allow_blank=False,
            )
            yield Button("START ALIGNMENT", variant="success", id="start")

        with Horizontal():
            with Vertical(classes="panel"):
                yield Static("ALIGNMENT STATUS", classes="heading")
                yield Static("Status: Ready", id="status")
                yield Static("Engine: Not selected", id="engine-status")
                yield Static("Matches: --", id="matches")

            with Vertical(classes="panel"):
                yield Static("GPU MONITOR", classes="heading")
                yield Static(
                    f"CUDA available: {'Yes' if cuda_available() else 'No'}",
                    id="gpu",
                )
                yield Static(
                    self.get_gpu_metrics(),
                    id="gpu-metrics",
                )

        with Vertical(classes="panel"):
            yield Static("PROCESSING", classes="heading")
            yield ProgressBar(total=None, id="progress")
            yield Static("Waiting for alignment...", id="progress-label")

        with Vertical(classes="panel"):
            yield Static("OFF-TARGET RESULTS", classes="heading")
            yield Static("No results yet.", id="results")

        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "start":
            return

        file_path = self.query_one("#file", Input).value.strip()
        guide = self.query_one("#guide", Input).value.strip().upper()
        mismatch_text = self.query_one("#mismatches", Input).value.strip()
        engine = self.query_one("#engine", Select).value

        if not file_path or not Path(file_path).is_file():
            self.set_status("Error: FASTA file not found.")
            return

        if not guide:
            self.set_status("Error: Enter a guide RNA sequence.")
            return

        try:
            max_mismatches = int(mismatch_text)
            if max_mismatches < 0:
                raise ValueError
        except ValueError:
            self.set_status("Error: Mismatches must be a non-negative integer.")
            return

        if engine == "gpu" and not cuda_available():
            self.set_status("Error: CUDA GPU is not available.")
            return

        self.query_one("#start", Button).disabled = True
        self.query_one("#progress-label", Static).update(
            "Alignment running..."
        )
        self.query_one("#progress", ProgressBar).update(total=None)
        self.query_one("#results", Static).update("Searching...")
        self.set_status("Processing...")

        self.run_worker(
            lambda: self.execute_alignment(
                file_path, guide, max_mismatches, engine
            ),
            thread=True,
            exclusive=True,
            group="alignment",
        )

    def execute_alignment(self, file_path, guide, max_mismatches, engine):
        try:
            if engine == "auto":
                use_gpu = cuda_available()
            else:
                use_gpu = engine == "gpu"

            if use_gpu:
                from geneweaver.gpu_strand_aligner import find_off_targets_both_strands
                results = find_off_targets_both_strands(
                    file_path, guide, max_mismatches=max_mismatches
                )
                engine_name = "GPU both-strand streaming"
            else:
                results = find_off_targets_streaming(
                    file_path,
                    guide,
                    max_mismatches=max_mismatches,
                    progress_callback=lambda event: self.call_from_thread(
                        self.update_progress, event
                    ),
                )
                engine_name = "CPU streaming"

            self.call_from_thread(
                self.alignment_finished, results, engine_name
            )

        except Exception as error:
            self.call_from_thread(
                self.alignment_failed, str(error)
            )

    def update_progress(self, event):
        processed = event["processed_bases"]
        record = event["record_id"]
        chunk_size = event["chunk_bases"]

        self.query_one("#progress-label", Static).update(
            f"Processed: {processed:,} bases | "
            f"Record: {record} | "
            f"Latest chunk: {chunk_size:,} bases"
        )

    def alignment_finished(self, results, engine_name):
        self.query_one("#engine-status", Static).update(f"Engine: {engine_name}")
        self.query_one("#matches", Static).update(f"Matches: {len(results)}")

        output = Text()
        guide = self.query_one("#guide", Input).value.strip().upper()

        for result in results[:30]:
            sequence = result["sequence"]
            strand = result.get("strand", "+")
            display_guide = (
                guide.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
                if strand == "-" else guide
            )
            output.append(
                f"Position: {result['position']} | Strand: {strand} | "
                f"Mismatches: {result['mismatches']}\n"
            )

            for index, base in enumerate(sequence):
                if index < len(display_guide) and base != display_guide[index]:
                    output.append(base, style="bold red")
                else:
                    output.append(base)
            output.append("\n\n")

        if not results:
            output.append("No off-target matches found.")

        self.query_one("#results", Static).update(output)
        self.query_one("#progress-label", Static).update("Alignment complete.")
        self.query_one("#progress", ProgressBar).update(progress=100)
        self.set_status("Ready")
        self.query_one("#start", Button).disabled = False

    def alignment_failed(self, error):
        self.set_status(f"Error: {error}")
        self.query_one("#progress-label", Static).update(
            "Alignment failed."
        )
        self.query_one("#results", Static).update(error)
        self.query_one("#start", Button).disabled = False

    def on_mount(self):
        self.set_interval(2.0, self.refresh_gpu_metrics)

    def refresh_gpu_metrics(self):
        self.query_one("#gpu-metrics", Static).update(self.get_gpu_metrics())

    def get_gpu_metrics(self):
        if not cuda_available():
            return "GPU metrics: CUDA device unavailable"
        if not shutil.which("nvidia-smi"):
            return "GPU metrics: nvidia-smi unavailable"
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            values = [v.strip() for v in result.stdout.strip().split(",")]
            if len(values) != 3:
                return "GPU metrics: Unexpected NVIDIA response"
            utilization, used, total = values
            return (
                f"GPU utilization: {utilization}%\n"
                f"GPU memory: {used} / {total} MiB"
            )
        except (subprocess.SubprocessError, OSError, ValueError):
            return "GPU metrics: Unable to retrieve telemetry"

    def set_status(self, message):
        self.query_one("#status", Static).update(f"Status: {message}")


if __name__ == "__main__":
    GeneWeaverDashboard().run()
