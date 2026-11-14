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

### Histidine buried-charge pKa correction (`-0.8`) for complexes

For protein–DNA or protein–protein complexes, the energy penalty for burying a charged histidine (His+) shifts its reference $\mathrm{p}K_a$ by `-0.8` (from `6.3` to `5.5` in `openCG/utils/charging_by_pKa.py`).

You can account for this `-0.8` shift in **one of two ways** (**do not apply both**, or the correction will be double-counted):

1. **During the simulation (`run.py`) — recommended when only specific His residues are buried/complexed:**
   Pass `--addPKAconst -0.8` together with `--addPKAconstIndices` listing the 0-based protein sequence indices of the affected His residues:

   ```bash
   python run.py ... --addPKAconst -0.8 --addPKAconstIndices 13 34
   ```

   > **Note:** `--addPKAconstIndices` must be provided; if it is left empty, `run.py` applies `0` to all residues even when `--addPKAconst` is set. If you launch runs via `sub.sh`, `sub.ps1`, or `run_all_pH.py`, add these two flags to the `run.py` command inside that script.

2. **During post-processing — when simulations were run with the default `pKaBase = 6.3`:**
   In `openCG/utils/charging_by_pKa.py`, the Monte Carlo transition energy depends on `pH - pKaRef`. Because `pH_real - (6.3 - 0.8) = (pH_real + 0.8) - 6.3`, a simulation run at nominal `pH_sim` with `pKaRef = 6.3` is equivalent to `pH_real = pH_sim - 0.8`.
   Accordingly, the analysis should read the raw `charges_pH<pH>.csv` files and apply `PH_CORRECTION = -0.8` to the pH axis (`corrected_pHs = [pH + PH_CORRECTION for pH in pHs]`) before fitting the titration curves and extracting $\mathrm{p}K_a$ values. Note that this post-hoc shift applies `-0.8` uniformly to all His residues in the output CSV (even if they are not necssarily buried by DNA).

## Quantum-mechanical (QM) calculations

The `QM_calculations/` directory provides representative ORCA input (`.inp`) and output (`.out`) files supporting the QM analysis of histidine-DNA interactions and complementing the coarse-grained (CG) simulation code.

- `GR_context/`: Protein-DNA interface calculations for the glucocorticoid receptor (GR), comparing protonated (HIP) and neutral (HID) histidine using r2SCAN-3c with CPCM(Water). The `AB`, `A_own`, and `B_own` files correspond to the complete complex and its separately evaluated protein and DNA components. `cp_HID_r2scan3c/` contains input and output files for all three; `cp_HIP_r2scan3c/` contains input files for all three and the output file for `AB`.
- `Guanine-N7_HIP_fragments_distance_scan/`: Representative histidine-guanine interaction calculations from the distance-dependent QM analysis, including geometry optimization with hydrogen relaxation and separate fragment single-point energies. These calculations use a different QM methodology, specified in the ORCA input files, with CPCM(Water).

**Reproducibility:** ORCA `.inp` files specify the molecular geometries, charges, multiplicities, computational methods, and constraints. The provided `.out` files contain calculated energies and optimization details; where an output file is not included, it can be regenerated by running the corresponding `.inp` file with ORCA. Interaction energies can be reconstructed as `E_int = E_AB - E_A - E_B`, using the relevant complex and fragment energies (1 Hartree = 627.5095 kcal/mol). Results obtained using different QM methods should be compared with the method differences taken into account.

These files provide representative QM calculations for evaluating the local energetic contributions of histidine-DNA contacts and their dependence on protonation state and interaction distance.

## License

This repository is licensed under the MIT License. See the `LICENSE` file for details.

Portions of the code in `openCG/` were adapted from the following projects and are distributed under their respective MIT Licenses:

- [OpenABC](https://github.com/ZhangGroup-MITChemistry/OpenABC) — see `openCG/LICENSE-OpenABC`.
- [Open3SPN2](https://https://github.com/cabb99/open3spn2) (3SPN.2c coarse-grained DNA model) — see `open3spn2/LICENSE.txt`.
