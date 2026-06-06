"""ChoiceSphere command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from choice_sphere.pipeline.analyzer import ChoiceSphereAnalyzer
from choice_sphere.autodrive.analyzer import AutoDriveAnalyzer

console = Console()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="choicesphere",
        description="ChoiceSphere — Video AI (Choice Analysis & Autonomous Driving)",
    )
    sub = parser.add_subparsers(dest="command")

    # Autodrive subcommand (Tesla/BYD style)
    ad = sub.add_parser("autodrive", help="AI autonomous driving overlay (Tesla/BYD style)")
    ad.add_argument("video", help="Dashcam / driving video path")
    ad.add_argument("-o", "--output", default="./outputs/autodrive", help="Output directory")
    ad.add_argument("--speed", type=float, default=60.0, help="Target speed km/h")
    ad.add_argument("--manual", action="store_true", help="Disable autopilot (human mode)")

    # Original choice analysis
    ch = sub.add_parser("analyze", help="Analyze choices in video (ChoiceSphere PFD)")
    ch.add_argument("video", help="Path to input video file")
    ch.add_argument("-o", "--output", default="./outputs", help="Output directory")
    ch.add_argument("-c", "--config", default=None, help="Config YAML path")
    ch.add_argument("--no-audio", action="store_true", help="Disable audio branch")
    ch.add_argument("--json", action="store_true", help="Print full JSON report")

    args = parser.parse_args(argv)

    if args.command == "autodrive":
        return _run_autodrive(args)
    if args.command == "analyze":
        return _run_analyze(args)

    # Default: show help and run autodrive demo hint
    parser.print_help()
    console.print("\n[dim]Quick start:[/dim] python3 scripts/autodrive_demo.py")
    return 0


def _run_autodrive(args) -> int:
    if not Path(args.video).exists():
        console.print(f"[red]Video not found:[/red] {args.video}")
        return 1

    console.print(Panel.fit(
        "[bold green]AutoDrive AI[/bold green]\n"
        "[dim]Tesla FSD / BYD DiPilot — Autonomous Driving Overlay[/dim]\n"
        "[dim]No human driver required[/dim]",
        border_style="green",
    ))

    analyzer = AutoDriveAnalyzer(target_speed_kmh=args.speed, autopilot=not args.manual)
    console.print(f"[yellow]Processing[/yellow] {args.video} ...")
    report = analyzer.analyze(args.video, output_dir=args.output)

    console.print(Panel(report.summary, title="AI Driving Summary", border_style="green"))
    console.print(f"[green]Output video:[/green] {report.output_video}")
    return 0


def _run_analyze(args) -> int:
    if not Path(args.video).exists():
        console.print(f"[red]Video not found:[/red] {args.video}")
        return 1

    console.print(Panel.fit(
        "[bold cyan]ChoiceSphere[/bold cyan]\n[dim]Parallel Fork Decoding[/dim]",
        border_style="cyan",
    ))

    analyzer = ChoiceSphereAnalyzer(config_path=args.config)
    report = analyzer.analyze(args.video, output_dir=args.output, enable_audio=not args.no_audio)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        _print_report(report)

    console.print(f"\n[green]Outputs saved to[/green] {args.output}/")
    return 0


def _print_report(report) -> None:
    table = Table(title="Analysis Summary", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Duration", f"{report.duration_sec:.1f}s")
    table.add_row("Forks detected", str(report.total_forks))
    table.add_row("Causal edges", str(len(report.graph.edges)))
    table.add_row("Counterfactuals", str(len(report.counterfactuals)))
    table.add_row("Decode mode", report.decode_mode.value)
    table.add_row("Throughput", f"{report.throughput_forks_per_sec:.2f} forks/s")
    table.add_row("Processing time", f"{report.processing_time_sec:.2f}s")
    table.add_row("Models", ", ".join(report.model_stack[:3]))
    console.print(table)

    if report.forks:
        tree = Tree("[bold]Decision Forks[/bold]")
        for fork in sorted(report.forks, key=lambda f: f.timestamp_start)[:12]:
            branch = tree.add(
                f"[{fork.timestamp_start:.1f}s] [yellow]{fork.category.value}[/yellow] "
                f"→ [green]{fork.selected_option}[/green] "
                f"(conf={fork.confidence:.2f}, mode={fork.decode_mode_used.value})"
            )
            for opt in fork.options:
                marker = "★" if opt.label == fork.selected_option else "○"
                branch.add(f"{marker} {opt.label}: {opt.probability:.2f}")
        console.print(tree)

    console.print(Panel(report.summary, title="Summary", border_style="green"))


if __name__ == "__main__":
    sys.exit(main())
