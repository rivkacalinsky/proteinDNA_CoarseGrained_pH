# HisDNAcode

This repository runs a coarse-grained protein–DNA simulation using OpenMM and the local `openCG` modules.

## Requirements

- Conda or Miniforge
- A machine with an OpenCL platform supported by OpenMM (typically a compatible GPU and OpenCL driver)

`run.py` selects the OpenMM `OpenCL` platform directly. The simulation cannot start on a machine where OpenMM has no compatible OpenCL platform. For example, the environment installed successfully on macOS Apple Silicon, but the test run stopped at minimization with `No compatible OpenCL platform is available`.

## Install the environment

From the repository root, create the Conda environment:

```bash
conda env create -f environment.yml
```

The environment is named `opencg-simulation` and pins OpenMM to 8.0.0. `setuptools<81` is included because PDBFixer currently imports `pkg_resources`.

You can check that the key packages import and that OpenMM is version 8.0 with:

```bash
conda run -n opencg-simulation python -c "import openmm, mdtraj, MDAnalysis, pdbfixer; print('OpenMM', openmm.__version__)"
```

## Configure and run

### Required PDB data

The `data/` directory is essential. It must contain the PDB structures used to build the simulation and define native protein–DNA contacts. The included files serve these roles:

| File | Contents and use |
| --- | --- |
| `5E69c.pdb` | Atomistic protein-only structure. This is the default protein input selected in `sub.sh`. |
| `bound_DNA_AA.pdb` | Atomistic protein–DNA complex used to identify native protein–DNA contacts. |
| `bound_DNA_cg.pdb` | Coarse-grained DNA structure corresponding to the bound complex; used as the DNA topology/reference for those contacts. It can be generated with the parsers included in `openCG`. |
| `DNA_AA.pdb` | Atomistic DNA-only structure used to build the DNA for the simulation. |

Keep the atomistic bound complex and its coarse-grained DNA reference consistent: they describe the same bound DNA and their residue ordering must correspond. The run script copies all PDB files from `data/` into `staging/`, where `run.py` expects them.

The current workflow reads `DNA_AA.pdb` with `UpPipiDNAParser.fromPDB`. To change the simulated DNA sequence, update that input structure or adapt the parser call to use `UpPipiDNAParser.fromSequence` in `openCG/forcefields/parsers/upPipi_parsers.py`.

### Run the simulation

Edit the variables near the top of `sub.sh` for your system, including the input protein PDB name, temperature, pH, ionic strength, DNA settings, output names, and step count. The script copies the PDB files in `data/` and the `openCG/` package into a local `staging/` directory.

Run from the repository root:

```bash
bash sub.sh
```

`sub.sh` activates the `opencg-simulation` environment and runs `run.py` from `staging/`. Generated files, including the trajectory, logs, and intermediate CSV/PDB files, are written there. The default run requests 4,000,000 steps and may take substantial time; lower `steps_total` in `sub.sh` for a shorter run.

To run `run.py` directly instead, activate the environment and run it from a directory containing the input PDB files and the `openCG/` directory:

```bash
conda activate opencg-simulation
python run.py --help
```

The `--help` output lists the simulation arguments. Keep the working directory set to the directory containing the PDB inputs because the script refers to DNA and bound-structure files using relative paths.

## License

This repository is licensed under the MIT License. See the `LICENSE` file for details.

Portions of the code in `openCG/` were adapted from the following projects and are distributed under their respective MIT Licenses:

- [OpenABC](https://github.com/ZhangGroup-MITChemistry/OpenABC) — see `openCG/LICENSE-OpenABC`.
- [LAMMPS-3SPN2](https://github.com/depablogroup/LAMMPS-3SPN2) (3SPN.2 coarse-grained DNA model) — see `openCG/LICENSE-LAMMPS-3SPN2`.
