from pathlib import Path

from numba import cuda
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from rich.text import Text
from rich.text import Span

from textual.widgets import (
    Header, Footer, Static, ProgressBar,
    Input, Button, Select
)

from src.geneweaver.streaming_aligner import find_off_targets_streaming
from src.geneweaver.gpu_streaming_aligner import find_off_targets_gpu_streaming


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
                    f"CUDA available: {'Yes' if cuda.is_available() else 'No'}",
                    id="gpu",
                )
                yield Static(
                    "GPU metrics: Not yet connected",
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

        if engine == "gpu" and not cuda.is_available():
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
                use_gpu = cuda.is_available()
            else:
                use_gpu = engine == "gpu"

            if use_gpu:
                results = find_off_targets_gpu_streaming(
                    file_path,
                    guide,
                    max_mismatches=max_mismatches,
                    progress_callback=lambda event: self.call_from_thread(
                        self.update_progress, event
                    ),
                )
                engine_name = "GPU streaming"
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
        self.query_one("#engine-status", Static).update(
            f"Engine: {engine_name}"
        )
        self.query_one("#matches", Static).update(
            f"Matches: {len(results)}"
        )
        self.query_one("#status", Static).update("Status: Complete")
        self.query_one("#progress", ProgressBar).update(
            total=1, progress=1
        )
        self.query_one("#progress-label", Static).update(
            "Alignment completed."
        )

        if results:
            output = Text()
            guide = self.query_one("#guide", Input).value.strip().upper()

            for index, result in enumerate(results[:30]):
                record_id = result.get("record_id", "N/A")
                position = result.get("position", "N/A")
                sequence = result.get("sequence", "")
                mismatches = result.get("mismatches", "N/A")

                output.append(
                    f"Record: {record_id} | Position: {position} | "
                    f"Mismatches: {mismatches}\n"
                )
                output.append("Guide:   ")
                output.append(guide + "\n")
                output.append("Target:  ")

                target_start = len(output)
                output.append(sequence)

                for base_index, (guide_base, target_base) in enumerate(
                    zip(guide, sequence)
                ):
                    if guide_base != target_base:
                        output.spans.append(
                            Span(
                                target_start + base_index,
                                target_start + base_index + 1,
                                style="bold red",
                            )
                        )

                output.append("\n")
                if index < min(len(results), 30) - 1:
                    output.append("\n")

            if len(results) > 30:
                output.append(
                    f"\n... and {len(results) - 30} more matches"
                )
        else:
            output = "No off-target matches found."

        self.query_one("#results", Static).update(output)
        self.query_one("#start", Button).disabled = False

    def alignment_failed(self, error):
        self.set_status(f"Error: {error}")
        self.query_one("#progress-label", Static).update(
            "Alignment failed."
        )
        self.query_one("#results", Static).update(error)
        self.query_one("#start", Button).disabled = False

    def set_status(self, message):
        self.query_one("#status", Static).update(f"Status: {message}")


if __name__ == "__main__":
    GeneWeaverDashboard().run()
