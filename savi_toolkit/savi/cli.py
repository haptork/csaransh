"""
CLI entry-point for SAVI.

Interactive wizard:  python -m savi
Direct mode:        savi analyze cascade.json --visualize count-5
"""

import argparse
import sys
from pathlib import Path


# ── interactive wizard ─────────────────────────────────────────────────────

def _prompt(msg, default=None):
    suffix = f" [{default}]" if default else ""
    val = input(f"{msg}{suffix}: ").strip()
    return val if val else default


def _wizard():
    print()
    print("SAVI Cascade Analysis Toolkit")
    print("\u2500" * 35)
    print("What would you like to do?")
    print("  [1] Analyze pre-processed data (JSON/pickle) \u2014 no C++ needed")
    print("  [2] Process from XYZ file (requires AnuVikar C++ library)")
    print("  [3] Re-visualize from pickle")
    print()

    choice = _prompt(">", "1")

    if choice == "1":
        _wizard_json()
    elif choice == "2":
        _wizard_xyz()
    elif choice == "3":
        _wizard_reviz()
    else:
        print(f"Unknown option: {choice}")
        sys.exit(1)


def _wizard_json():
    from .easy import process_json

    path = _prompt("Path to JSON/pickle file")
    if not path:
        print("No file given."); return
    p = Path(path).resolve()
    if not p.exists():
        print(f"File not found: {p}"); return

    vis = _prompt("Generate HTML visualizations? [Y/n]", "y")
    vis_flag = True
    if vis.lower().startswith("n"):
        vis_flag = False
    else:
        vis_spec = _prompt("How many? [all / count-5 / specific indices]", "count-5")
        vis_flag = vis_spec

    out_dir = _prompt("Output directory", "./savi_output")
    process_json(p, output_dir=out_dir, visualize=vis_flag)


def _wizard_xyz():
    from .easy import process_xyz
    from .material_presets import PRESETS

    path = _prompt("Path to XYZ file")
    if not path:
        print("No file given."); return
    p = Path(path).resolve()
    if not p.exists():
        print(f"File not found: {p}"); return

    materials = list(PRESETS.keys())
    mat_str = "/".join(materials) + "/custom"
    mat = _prompt(f"Material [{mat_str}]", "W")

    if mat.lower() == "custom":
        struct = _prompt("Crystal structure [bcc/fcc/hcp]", "bcc")
        lc = float(_prompt("Lattice constant (a) [\u00c5]", "3.17"))
        params = {"structure": struct, "lat_param": lc,
                  "xyz_column_start": 3, "xyz_file_type": "LAMMPS-XYZ", "is_ref": False}
        if struct == "hcp":
            lcc = float(_prompt("Lattice constant c [\u00c5]", str(round(lc * 1.633, 3))))
            params["lat_c"] = lcc
            params["ca_ratio"] = round(lcc / lc, 4)
        mat = params

    out_dir = _prompt("Output directory", "./savi_output")
    vis = _prompt("Generate HTML visualization? [Y/n]", "y")
    process_xyz(p, material=mat, output_dir=out_dir,
                visualize=not vis.lower().startswith("n"))


def _wizard_reviz():
    from .cascade_visualization import plot_cascade
    import pickle as pkl

    path = _prompt("Path to pickle file")
    if not path:
        print("No file given."); return
    p = Path(path).resolve()
    if not p.exists():
        print(f"File not found: {p}"); return

    with open(p, 'rb') as f:
        data = pkl.load(f)
    cascades = data if isinstance(data, list) else [data]
    print(f"Loaded {len(cascades)} cascade(s).")

    out_dir = Path(_prompt("Output directory", "./savi_output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, c in enumerate(cascades):
        cid = c.get('id', i)
        fig = plot_cascade(c, show_bulk=True)
        if fig:
            out = out_dir / f"cascade_{cid}_vis.html"
            fig.write_html(str(out))
            print(f"  \u2192 {out}")
    print("Done.")


# ── direct CLI ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="savi",
        description="SAVI Cascade Analysis Toolkit",
    )
    sub = parser.add_subparsers(dest="command")

    # savi analyze
    p_analyze = sub.add_parser("analyze", help="Analyze JSON/pickle cascade data")
    p_analyze.add_argument("input", help="Path to JSON or pickle file")
    p_analyze.add_argument("-o", "--output-dir", default="./savi_output")
    p_analyze.add_argument("--visualize", default="count-5",
                           help="'all', 'none', 'count-N', or comma-separated indices")
    p_analyze.add_argument("--cascade-limit", type=int,
                           help="Process only first N cascades from file")
    p_analyze.add_argument("--method", default="fast2",
                           choices=["standard", "fast", "fast2", "gpu", "cuda"])
    p_analyze.add_argument("--classification-backend", default="standard",
                           choices=["standard", "fast", "fast2", "gpu", "cuda"],
                           help="Backend for classification neighborhood construction")
    p_analyze.add_argument("--alpha", type=float, default=0.03, dest="alpha_value")
    p_analyze.add_argument("--dislocations-only", action="store_true",
                           help="Run only dislocation-loop analysis (skip ML enrichment)")
    p_analyze.add_argument("--skip-ml-enrichment", action="store_true",
                           help="Disable ML enrichment/classification stage")
    p_analyze.add_argument("--ml-only", action="store_true",
                           help="Run ML enrichment/classification only (skip dislocation analysis)")

    # savi xyz
    p_xyz = sub.add_parser("xyz", help="Process XYZ file (needs AnuVikar C++ lib)")
    p_xyz.add_argument("input", help="Path to XYZ file")
    p_xyz.add_argument("-m", "--material", default="W")
    p_xyz.add_argument("-o", "--output-dir", default="./savi_output")
    p_xyz.add_argument("--visualize", action="store_true", default=True)
    p_xyz.add_argument("--no-visualize", dest="visualize", action="store_false")
    p_xyz.add_argument("--method", default="fast2",
                       choices=["standard", "fast", "fast2", "gpu", "cuda"])
    p_xyz.add_argument("--classification-backend", default="standard",
                       choices=["standard", "fast", "fast2", "gpu", "cuda"],
                       help="Backend for classification neighborhood construction")
    p_xyz.add_argument("--alpha", type=float, default=0.03, dest="alpha_value")
    p_xyz.add_argument("--dislocations-only", action="store_true",
                       help="Run only dislocation-loop analysis (skip ML enrichment)")
    p_xyz.add_argument("--skip-ml-enrichment", action="store_true",
                       help="Disable ML enrichment/classification stage")
    p_xyz.add_argument("--ml-only", action="store_true",
                       help="Run ML enrichment/classification only (skip dislocation analysis)")

    for command in (p_analyze, p_xyz):
        command.add_argument("--hcp-sites", action="store_true",
                             help="Report only HCP ideal-site displacement networks (includes partials)")
        command.add_argument("--detect-partials", action="store_true",
                             help="Include supported partial dislocations in FCC and HCP analyses")
    p_xyz.add_argument("--hcp-full-basal-scan", action="store_true",
                       help="Search HCP coordinates for verified full basal spans in perfect-only mode")
    p_xyz.add_argument("--periodic-cells", nargs=3, type=int, metavar=("NX", "NY", "NZ"),
                       help="Full periodic atom dump with these orthogonal unit-cell counts")
    p_xyz.add_argument("--constructed-defect", action="store_true",
                       help="Disable native cascade sanity checks for deliberately constructed defects")
    p_xyz.add_argument("--anuvikar-lib", help="Path to the AnuVikar shared library")
    p_xyz.add_argument("--lat-param", type=float, help="Crystal lattice parameter a in Å")
    p_xyz.add_argument("--lat-c", type=float, help="HCP lattice parameter c in Å")
    args = parser.parse_args()

    if args.command is None:
        # no subcommand → interactive wizard
        _wizard()
    elif args.command == "analyze":
        if args.dislocations_only and args.ml_only:
            parser.error("--dislocations-only and --ml-only cannot be used together.")
        from .easy import process_json
        kwargs = dict(
            hcp_sites=args.hcp_sites,
            **({'detect_partials': True} if args.detect_partials else {}),
            method=args.method,
            alpha_value=args.alpha_value,
            classification_backend=args.classification_backend,
            dislocations_only=args.dislocations_only,
            run_ml_enrichment=not args.skip_ml_enrichment,
            run_dislocation_analysis=not args.ml_only,
        )
        if args.cascade_limit:
            kwargs['cascade_limit'] = args.cascade_limit
        process_json(
            args.input, output_dir=args.output_dir,
            visualize=args.visualize, **kwargs
        )
    elif args.command == "xyz":
        if args.dislocations_only and args.ml_only:
            parser.error("--dislocations-only and --ml-only cannot be used together.")
        from .easy import process_xyz
        from .material_presets import get_preset
        material = get_preset(args.material)
        if args.lat_param is not None:
            material["lat_param"] = args.lat_param
        if args.lat_c is not None:
            material["lat_c"] = args.lat_c
        if material.get("structure") == "hcp" and (args.lat_param is not None or args.lat_c is not None):
            material["ca_ratio"] = material["lat_c"] / material["lat_param"]
        options = {"safe_run_checks": False} if args.constructed_defect else {}
        if args.anuvikar_lib:
            options["anuvikar_lib"] = args.anuvikar_lib
        if args.periodic_cells:
            if min(args.periodic_cells) < 1:
                parser.error("--periodic-cells requires positive counts")
            material["is_ref"] = False
            options["ignore_boundary_defects"] = False
            options.update(zip(("n_cells_x", "n_cells_y", "n_cells_z"), args.periodic_cells))
        process_xyz(
            args.input, material=material, hcp_full_basal_scan=args.hcp_full_basal_scan, **options,
            output_dir=args.output_dir, visualize=args.visualize,
            hcp_sites=args.hcp_sites,
            **({'detect_partials': True} if args.detect_partials else {}),
            method=args.method,
            alpha_value=args.alpha_value,
            classification_backend=args.classification_backend,
            dislocations_only=args.dislocations_only,
            run_ml_enrichment=not args.skip_ml_enrichment,
            run_dislocation_analysis=not args.ml_only,
        )


if __name__ == "__main__":
    main()
