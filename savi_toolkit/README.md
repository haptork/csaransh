# SAVI Toolkit

Savi-Bhransha (SAVI) reconstructs interstitial and vacancy loops from atomic displacements in BCC, FCC and HCP crystals. The toolkit combines the [AnuVikar C++ engine](anuvikar/), [Python analysis](savi/) and the [CSaransh2 viewer](csaransh2/). You can inspect the displaced rows, Burgers vectors, loop rims and partial dislocations together in a single 3D view.

## Benchmarks

The [Savi-Bhransha benchmark release](https://github.com/haptork/csaransh/releases/tag/savi-bhransha-benchmarks-v1) includes 2,509 atomic configurations, the paired SAVI and DXA results, and an offline viewer. See `SAVI/docs/Reproduce.md` in volume 01 for the commands to replay individual states.

For HCP contours without a single assigned Burgers vector, the optional `burgers_likely` record (`burgersLikely` in viewer exports) describes the family supported by the displacements. Its percentage measures the share of half-step readings for a single layer or the relative basal shift towards the selected parent for two layers. It is not a probability.

## Install from source

Use Python 3.11 or 3.12, CMake, Make, a C++14 compiler and an MPI implementation with development headers. On macOS you can install CMake and Open MPI with Homebrew after installing the Xcode command line tools. On Ubuntu the native packages are `build-essential cmake libopenmpi-dev openmpi-bin`.

Run the following from the repository root. Keep the working directory at `savi_toolkit` for the Python examples.

```sh
cd savi_toolkit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash build_anuvikar.sh
python -m savi --help
```

The build creates `anuvikar/_build/libanuvikar_shared.so` on Linux or `anuvikar/_build_mac/libanuvikar_shared.dylib` on macOS. SAVI locates the library relative to the source tree.

## Try a synthetic loop

```sh
python example.py
```

This generates a small HCP crystal with a basal interstitial loop, runs AnuVikar and SAVI, and writes `savi_output/loop.json`. Follow the [viewer instructions](csaransh2/README.md) to open this file. The example builds its own coordinates and requires no simulation data downloads.

## Analyse a snapshot

For a periodic tungsten LAMMPS dump with columns `id type x y z`, adapt the lattice constant in ångströms and the three unit-cell counts to your simulation.

```sh
python -m savi xyz snapshot.dump -m W --lat-param 3.17 --periodic-cells 40 40 40 --dislocations-only
```

For a viewer export, use the Python interface in the same directory.

```python
from savi import process_xyz
from savi.cascade_to_json import export_cascade_for_threejs

frame = process_xyz(
    "snapshot.dump", material="W", lat_param=3.17,
    n_cells_x=40, n_cells_y=40, n_cells_z=40,
    ignore_boundary_defects=False, dislocations_only=True, visualize=False,
)
export_cascade_for_threejs(frame, "frame.json")
```

Check the [material presets](savi/material_presets.py) for column order and lattice constants. For other formats or materials, supply a material dictionary as in [example.py](example.py). Use `--detect-partials` for FCC and HCP partials or `--hcp-sites` for HCP reconstruction from ideal-site displacements. Run `python -m savi xyz --help` for further options.

## Tests

```sh
python -m pip install pytest
case "$(uname)" in
  Darwin) export ANUVIKAR_LIB="$PWD/anuvikar/_build_mac/libanuvikar_shared.dylib" ;;
  Linux) export ANUVIKAR_LIB="$PWD/anuvikar/_build/libanuvikar_shared.so" ;;
esac
python -m pytest -q
```

The viewer has a separate test suite. The toolkit uses the [repository licence](../LICENSE).
