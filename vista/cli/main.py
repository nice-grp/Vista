"""CLI Main Entry Point

This module handles command-line argument parsing and invocation of the VISTA processing pipeline.
"""
import argparse
import os
import sys

from vista.core.pipeline import run_pipeline


def parse_args(argv: list[str]) -> argparse.Namespace:
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="VISTA CLI: generate structure from prompt file",
    )
    parser.add_argument("prompt_path", help="Path to prompt file (text/markdown)")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument(
        "--structure",
        dest="structure_path",
        default=None,
        help="Path to structure.json to skip LLM and generate IR directly",
    )
    parser.add_argument(
        "--grid-plan",
        dest="grid_plan_path",
        default=None,
        help="Path to grid_plan.json to skip LLM grid planning",
    )
    parser.add_argument(
        "--grid_plan",
        dest="grid_plan_path",
        help="Alias for --grid-plan",
    )
    parser.add_argument(
        "--force-font-size",
        dest="force_font_size",
        type=int,
        default=None,
        help="Force spacing.font_size_base to this value when calling grid planner LLM",
    )
    parser.add_argument(
        "--output-filename",
        dest="output_filename",
        type=str,
        default=None,
        help="If provided, copy the final DrawIO to this filename at project root (will overwrite)",
    )
    return parser.parse_args(argv)


def _project_root() -> str:
    # Get the project root directory path
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _normalize_path(path: str | None, root: str) -> str | None:
    # Normalize relative paths to absolute paths
    # If path is relative, it's relative to the project root directory
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    prefix = f"vista{os.sep}"
    if path.startswith(prefix):
        path = path[len(prefix):]
    return os.path.join(root, path)


def main(argv: list[str]) -> int:
    """Main program entry point
    
    Args:
        argv: Command-line argument list
        
    Returns:
        Exit code: 0 success, 1 missing required files, 2 processing error
    """
    # Parse and normalize command-line arguments
    args = parse_args(argv)
    root = _project_root()
    prompt_path = _normalize_path(args.prompt_path, root)
    output_dir = _normalize_path(args.output_dir, root)
    structure_path = _normalize_path(args.structure_path, root)
    grid_plan_path = _normalize_path(args.grid_plan_path, root)

    # Validate input file and output directory
    if not prompt_path or not os.path.isfile(prompt_path):
        print(f"Prompt file not found: {prompt_path or args.prompt_path}")
        return 1
    if not output_dir:
        print("Output directory is not set")
        return 1
    os.makedirs(output_dir, exist_ok=True)
    
    # Execute the processing pipeline
    layout_overrides = {}
    if getattr(args, "force_font_size", None):
        layout_overrides["force_font_size"] = args.force_font_size
    result = run_pipeline(
        prompt_path,
        output_dir,
        structure_path=structure_path,
        grid_plan_path=grid_plan_path,
        layout_overrides=layout_overrides or None,
        output_filename=getattr(args, "output_filename", None),
    )
    
    # Output results
    if result.success:
        from vista.util.token_tracker import get_tracker
        report_text = get_tracker().report()
        print("\n" + report_text)
        
        # Write the report to a document
        report_path = os.path.join(output_dir, "token_report.txt")
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_text)
        except Exception as e:
            print(f"Failed to save token report: {e}")
            
        print(f"Done. Artifacts: {result.run_dir}")
        return 0
    print(f"Completed with issues. See log: {result.log_path}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
