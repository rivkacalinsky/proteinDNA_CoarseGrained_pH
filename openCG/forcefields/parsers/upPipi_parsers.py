import numpy as np
import pandas as pd
from itertools import product
from openCG.utils import helper_functions
from openCG.lib import _amino_acids, _rna_nucleotides, _rna_beads, _kcal_to_kj, _angstrom_to_nm
from openCG.utils.shadow_map import find_ca_pairs_from_atomistic_pdb,find_ca_pairs_from_atomistic_pdb_dna
import mdtraj
import scipy.spatial.distance as sdist
import sys
import os
from pathlib import Path
import configparser
from openCG.forcefields.parsers.pdb import parseConfigTable, writePDB, parsePDB, fixPDB, pdb2table
from openCG.forcefields.parsers.geometry import Transform
import openmm.unit as unit
import itertools
__location__ = Path(__file__).parent.resolve()

_upPipi_mass_dict = dict(ALA=71.08, ARG=156.20, ASN=114.10, ASP=115.10, CYS=103.10, 
                        GLN=128.10, GLU=129.10, GLY=57.05, HIS=137.10, ILE=113.20, 
                        LEU=113.20, LYS=128.20, MET=131.20, PHE=147.20, PRO=97.12, 
                        SER=87.08, THR=101.10, TRP=186.20, TYR=163.20, VAL=99.07, 
                        PHO=62.97, SUG=131.11, A=134.12, C=110.09, G=152.13, 
                        U=111.08,HIP=137.10,HIE=137.10,PO4=95.0,
                        ASH=115.10,GLH=129.10,TYM=163.2,ARN=156.20,LYN=128.20,EXC=150,EXN=150,EXP=150,GLS=146,ARO=88,GLD=190,PHD=50)

_upPipi_charge_dict = dict(ALA=0.0, ARG=1, ASN=0.0, ASP=-1, CYS=0.0, 
                          GLN=0.0, GLU=-1, GLY=0.0, HIS=0.0, ILE=0.0,
                          LEU=0.0, LYS=1, MET=0.0, PHE=0.0, PRO=0.0,
                          SER=0.0, THR=0.0, TRP=0.0, TYR=0.0, VAL=0.0, PHO=-1,
                          SUG=0.0, A=0.0, C=0.0, G=0.0, U=0.0, HIE=0.1, HIP=1,PO4=-1,
                          ASH=0.0,GLH=0.0,TYM=-1,ARN=0.0,LYN=0.0,EXC=0,EXN=-1,EXP=1,GLS=-1,ARO=1,GLD=-1,PHD=0)

# _MPipi_charge_dict = dict(ALA=0.0, ARG=0.75, ASN=0.0, ASP=-0.75, CYS=0.0, 
#                           GLN=0.0, GLU=-0.75, GLY=0.0, HIS=0.0, ILE=0.0,
#                           LEU=0.0, LYS=0.75, MET=0.0, PHE=0.0, PRO=0.0,
#                           SER=0.0, THR=0.0, TRP=0.0, TYR=0.0, VAL=0.0, PHO=-0.75,
#                           SUG=0.0, A=0.0, C=0.0, G=0.0, U=0.0, HIE=0.0, HIP=0.75,
#                           ASH=0.0,GLH=0.0,TYM=-0.75,ARN=0.0,LYN=0.0,EXC=0,EXN=-1,EXP=1)


# class UpPipiProteinDNAParser(object):
#     def __init__(self,periodic=False):
#         "initialization"
#         self.periodic = self.periodic = periodic
    
#         # print(df_atoms)
#         import pandas as pd
#         import mdtraj as md
#         import numpy as np

#     def load_ca_topology_mapping(self,top_ca_path):
#         traj = mdtraj.load_pdb(top_ca_path)
#         df_top = traj.top.to_dataframe()[0]
#         df_top['resSeq'] = [atom.residue.resSeq for atom in traj.top.atoms]
#         df_top['chainID'] = [atom.residue.chain.index for atom in traj.top.atoms]
#         df_top['resName'] = [atom.residue.name for atom in traj.top.atoms]
#         df_top['name'] = [atom.name for atom in traj.top.atoms]
#         df_top['index'] = df_top.index
#         df_top = df_top[df_top['name'] == 'CA'].reset_index(drop=True)

#         # Build a unique key similar to `unique_resSeq`
#         df_top['key'] = df_top['chainID'].astype(str) + '_' + df_top['resSeq'].astype(str)
#         top_map = {key: i for i, key in enumerate(df_top['key'])}
#         return top_map, df_top

#     # Re-index residue ids in CG format using top_map
#     def remap_protein_residue_ids(self, df_contacts, df_atoms, top_map):
#         new_rows = []

#         for _, row in df_contacts.iterrows():
#             prot_id, base_id, dist, eps = row

#             # Locate the protein residue's resSeq and chainID
#             match = df_atoms[df_atoms['unique_resSeq'] == prot_id]
#             if len(match) == 0:
#                 continue  # not found
#             resSeq = match.iloc[0]['resSeq']
#             chainID = match.iloc[0]['chainID']

#             key = f"{int(chainID)}_{int(resSeq)}"
#             if key in top_map:
#                 remapped_id = top_map[key]
#                 new_rows.append([remapped_id, base_id, dist, eps])

#         return pd.DataFrame(new_rows, columns=["residue_id", "base_id", "distance", "epsilon"])


#     def parse_protein_dna(self,pdb_aa_path, top_ca_path):

#         df_contacts,df_atoms = find_ca_pairs_from_atomistic_pdb_dna(pdb_aa_path, frame=0, radius=0.1, bonded_radius=0.05, cutoff=0.8)
#         # print(f"Found contacts", df_contacts)
#         # print(f"Found", df_atoms)
#         top_map, df_top = self.load_ca_topology_mapping(top_ca_path)
#         # print(f"Top mapping", top_map)
#         remapped_df = self.remap_protein_residue_ids(df_contacts, df_atoms, top_map)

#         self.native_dna_bonds = remapped_df

#     # def parse_protein_dna(self,pdb_path, cutoff=8.0):
#     #     from Bio.PDB import PDBParser
#     #     """
#     #     Parse a PDB file and return pairs between protein CA atoms and DNA base atoms 
#     #     (excluding 'P' and 'S') within a specified cutoff.

#     #     Parameters:
#     #     -----------
#     #     pdb_path : str
#     #         Path to the PDB file.
#     #     cutoff : float
#     #         Distance cutoff (in Å) to define interactions.

#     #     Returns:
#     #     --------
#     #     pd.DataFrame
#     #         DataFrame containing [protein_idx, dna_idx, distance] pairs.
#     #     """
#     #     parser = PDBParser(QUIET=True)
#     #     structure = parser.get_structure("TOP", pdb_path)
        
#     #     ca_atoms = []
#     #     dna_base_atoms = []

#     #     for atom in structure.get_atoms():
#     #         resname = atom.get_parent().get_resname()
#     #         chain = atom.get_parent().get_parent().id
#     #         atom_name = atom.name
#     #         idx = atom.get_serial_number()

#     #         # Protein CA atoms
#     #         if atom_name == "CA" and resname not in {"DA", "DC", "DG", "DT"}:
#     #             ca_atoms.append((idx, atom.coord))
#     #         # DNA base atoms (exclude sugar and phosphate)
#     #         elif resname in {"DA", "DC", "DG", "DT"} and atom_name not in {"P", "S"}:
#     #             dna_base_atoms.append((idx, atom.coord))
        
#     #     result = []
#     #     epsilon = 4.2 #*2  # kJ/mol, K/2 to K conversion factor
#     #     for prot_idx, prot_coord in ca_atoms:
#     #         for dna_idx, dna_coord in dna_base_atoms:
#     #             dist = np.linalg.norm(prot_coord - dna_coord)
#     #             if dist <= cutoff:
#     #                 result.append([prot_idx, dna_idx, round(dist/10, 3), epsilon])
        
#     #     self.native_dna_bonds = pd.DataFrame(result, columns=["a1", "a2", "mu", "epsilon"])
import pandas as pd
import mdtraj as md
import numpy as np

_amino_acids = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU',
                'GLY', 'HIS', 'HIE', 'ILE', 'LEU', 'LYS', 'MET',
                'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL','HIP', 'ARN','ASH','GLH']


class UpPipiProteinDNAParser(object):
    def __init__(self, periodic=False):
        self.periodic = periodic
        self.native_dna_bonds = None

    def load_ca_topology_mapping(self, top_ca_path):
        traj = md.load_pdb(top_ca_path)
        df_top = traj.top.to_dataframe()[0] 
        # add xyz coordinate to the dataframe
        coords = traj.xyz[0]  # shape: (n_atoms, 3)
        df_top[['x', 'y', 'z']] = coords       
        return df_top
    
    def fix_resSeq_per_chain(self,df_atoms):
        # Make a copy to avoid modifying the original dataframe
        df = df_atoms.copy()

        # Create a mapping: for each chainID, reset resSeq values starting from 1
        new_resSeq = []

        for chain_id, group in df.groupby('chainID'):
            # Get unique (original) resSeq values in the order they appear
            unique_resSeqs = group['resSeq'].drop_duplicates().tolist()
            resSeq_map = {old: new for new, old in enumerate(unique_resSeqs, start=1)}

            # Apply the mapping to this chain
            new_resSeq.extend(group['resSeq'].map(resSeq_map))

        # Assign back the fixed resSeq column
        df['resSeq'] = new_resSeq
        return df

    def remap_protein_residue_ids(self, df_contacts, df_atoms, df_top, epsilon_scale=1.0):
        # we want to translate the df_contacts with indices from unique_resSeq in df_atoms to indices in df_top
        new_rows = []
        # first run over the df_atoms and fix the resSeq which do not start from 1 in a new chainID
        df_atoms = self.fix_resSeq_per_chain(df_atoms)
        df_top = self.fix_resSeq_per_chain(df_top)
        # print("Fixed resSeq in df_atoms:\n", df_atoms)
        # for each residue in df_contacts index the unique_resSeq in df_atoms line and extract resSeq and chainID
        for _, row in df_contacts.iterrows():
            a1_idx = row["residue_id"]
            a2_idx = row["base_id"]
            epsilon = row["epsilon"]
            # locate the protein residue's resSeq and chainID
            match1 = df_atoms[df_atoms['unique_resSeq'] == a1_idx]
            # read the first match
            chainID_a1 = match1.iloc[0]['chainID']
            resSeq_a1 = match1.iloc[0]['resSeq']

            match2 = df_atoms[df_atoms['unique_resSeq'] == a2_idx]
            # read the first match
            chainID_a2 = match2.iloc[0]['chainID']
            resSeq_a2 = match2.iloc[0]['resSeq']

            # now run in df_top and find the index ('serial') of the residue with chainID and resSeq
            match_cg_a1 = df_top[(df_top['chainID'] == chainID_a1) & (df_top['resSeq'] == resSeq_a1)]
            match_cg_a2 = df_top[
                        (df_top['chainID'] == chainID_a2) &
                        (df_top['resSeq'] == resSeq_a2) &
                        (df_top['name'].isin(['A', 'C', 'G', 'U', 'T']))
                    ]

            if len(match_cg_a1) == 0 or len(match_cg_a2) == 0:
                print(f"Warning: No match found for residue {a1_idx} or {a2_idx} in df_top.")
                continue
            elif len(match_cg_a1) > 1 or len(match_cg_a2) > 1:
                print(f"Warning: Multiple matches found for residue {a1_idx} or {a2_idx} in df_top. Using the first match.")
                continue
            # read the first match for a1 beacuse it is protein residue
            residue_id_a1 = match_cg_a1.iloc[0]['serial']
            residue_id_a2 = match_cg_a2.iloc[0]['serial']
            # calculate distance
            a1_pos = [match_cg_a1.iloc[0]['x'], match_cg_a1.iloc[0]['y'], match_cg_a1.iloc[0]['z']]
            a2_pos = [match_cg_a2.iloc[0]['x'], match_cg_a2.iloc[0]['y'], match_cg_a2.iloc[0]['z']]
            distance = np.linalg.norm(np.array(a1_pos) - np.array(a2_pos)) 
            new_rows.append([residue_id_a1, residue_id_a2, distance, epsilon*epsilon_scale])

            # query unique_resSeq in df_atoms
        return pd.DataFrame(new_rows, columns=["a1", "a2", "mu", "epsilon"])

    def parse_protein_dna(self, pdb_aa_path, top_ca_path,epsilon_scale=1.0):
        from openCG.utils.shadow_map import find_ca_pairs_from_atomistic_pdb_dna

        # df_contacts, df_atoms = find_ca_pairs_from_atomistic_pdb_dna(
        #     pdb_aa_path, frame=0, radius=0.08, bonded_radius=0.05, cutoff=0.7
        # )
        #not for mbp1: below
        df_contacts, df_atoms = find_ca_pairs_from_atomistic_pdb_dna(
            pdb_aa_path, frame=0, radius=0.15, bonded_radius=0.05, cutoff=0.5
        )
        # print("Found contacts", df_contacts)
        # print("Found", df_atoms)

        df_top = self.load_ca_topology_mapping(top_ca_path)
        # print("Top mapping", df_top)

        remapped_df = self.remap_protein_residue_ids(df_contacts, df_atoms, df_top, epsilon_scale)
        # print("Remapped contacts", remapped_df)


        self.native_dna_bonds = remapped_df

# Let me know if you want me to run this function on a provided PDB or return only the function definition.

    # def parse_protein_dna(self, top):
    #     # traj = mdtraj.load_pdb(top)
    #     native_dna_bonds = find_ca_pairs_from_atomistic_pdb(top, 0, 0.1, 0.05, 0.6, box=None, use_pbc=self.periodic)
    #     self.native_dna_bonds = native_dna_bonds

class UpPipiProteinParser(object):
    """
    SMOG protein parser.
    """
    def __init__(self, ca_pdb, sequence=None, atomistic_pdb=None, default_parse=True,add_dyes=False,dyes_idx=[],charged_indices=[]):
        """
        Initialize a protein with SMOG model. 
        
        Parameters
        ----------
        atomistic_pdb : str
            Path for the atomistic pdb file. 
        
        ca_pdb : str
            path for the CA pdb file. 
        
        default_parse : bool
            Whether to parse with default settings. 
        
        """
        self.atomistic_pdb = atomistic_pdb
        self.pdb = ca_pdb
        self.atoms = helper_functions.parse_pdb(ca_pdb)
        # check if all the atoms are protein CA atoms
        assert ((self.atoms['resname'].isin(_amino_acids)).all() and self.atoms['name'].eq('CA').all())
        if default_parse:
            #print('Parse configuration with default settings.')
            self.parse_mol(sequence,add_dyes=add_dyes,dyes_idx=dyes_idx)

    @classmethod
    def from_atomistic_pdb(cls, atomistic_pdb, ca_pdb, write_TER=False, default_parse=True, charged_indices=[]):
        """
        Initialize an mpipi model protein from atomistic pdb. 
        
        Parameters
        ----------
        atomistic_pdb : str
            Path for the input atomistic pdb file. 
        
        ca_pdb : str
            Path for the output CA pdb file. 
            
        write_TER : bool
            Whether to write TER between two chains. 
        
        default_parse : bool
            Whether to parse with default settings. 
        
        """
        helper_functions.atomistic_pdb_to_ca_pdb(atomistic_pdb, ca_pdb, write_TER, charged_indices)
        return cls(ca_pdb, atomistic_pdb=atomistic_pdb, default_parse=default_parse)
    
    @classmethod
    def from_sequence(cls, sequence, pdb_file, default_parse=False):
        pdb_atoms = helper_functions.build_bent_CA_chain(sequence, r0=0.38, perturbation=0.01)
        helper_functions.write_pdb(pdb_atoms, pdb_file, write_TER=False)
        return cls(pdb_file, default_parse=default_parse)
    
    def parse_exclusions(self, exclude12=True, exclude13=True, exclude14=False, exclude_native_pairs=True):
        """
        Parse nonbonded exclusions based on bonds, angles, dihedrals, and native pairs.
        
        Parameters
        ----------
        exclude12 : bool
            Whether to exclude nonbonded interactions between 1-2 atom pairs. 
        
        exclude13 : bool
            Whether to exclude nonbonded interactions between 1-3 atom pairs. 
        
        exclude14 : bool
            Whether to exclude nonbonded interactions between 1-4 atom pairs. 
        
        exclude_native_pairs : bool
            Whether to exclude nonbonded interactions between native pairs. 
        
        """
        exclusions = []
        if exclude12 and hasattr(self, 'protein_bonds'):
            for i, row in self.protein_bonds.iterrows():
                exclusions.append((int(row['a1']), int(row['a2'])))
        if exclude13 and hasattr(self, 'protein_angles'):
            for i, row in self.protein_angles.iterrows():
                exclusions.append((int(row['a1']), int(row['a3'])))
        if exclude14 and hasattr(self, 'protein_dihedrals'):
            for i, row in self.protein_dihedrals.iterrows():
                exclusions.append((int(row['a1']), int(row['a4'])))
        if not self.native_pairs is None:
            if exclude_native_pairs and hasattr(self, 'native_pairs'):
                for i, row in self.native_pairs.iterrows():
                    exclusions.append((int(row['a1']), int(row['a2'])))
        exclusions = np.array(sorted(exclusions))
        if len(exclusions) > 0:
            self.exclusions = pd.DataFrame(exclusions, columns=['a1', 'a2']).drop_duplicates(ignore_index=True)
        else:
            self.exclusions = pd.DataFrame(columns=['a1', 'a2'])
        self.protein_exclusions = self.exclusions.copy()

    def update_dihedrals_from_sequence(self, sequence):
        # Define constants for k values in kJ
        # milan's value like 1.1 is mutiplied by 4.2 to convet to kj/mol and by 2 beacuse K dihedral is K/2 not K (so double its value to get desired K)
        kextend = 1.1 * 4.2 * 2
        kextend_weak = 0.4 * 4.2 * 2
        kwildcard = 0.7 * 4.2 * 2
        kcompact = 0.7 * 4.2 * 2
        kcompact_weak = 0.3 * 4.2 * 2

        # Define `phi0` values (in radians)
        phi_default = 0.0
        phi_extended = 2 # radians
        phi_weak = 1 # radians
        
        # Create an empty DataFrame initialized to `k_dihedral = 0` and `phi0 = 0`
        new_dihedrals = self.protein_dihedrals.copy()
        new_dihedrals['phi0'] = phi_default
        new_dihedrals['k_dihedral'] = 0.0

        # Create flag list based on proline (`P`) and its neighbors
        flag = []
        for index in range(len(sequence)):
            if sequence[index] == 'P':
                if (index > 2 and index < len(sequence) - 3 and
                    sequence[index - 1] != 'P' and sequence[index - 2] != 'P' and sequence[index - 3] != 'P' and
                    sequence[index + 1] != 'P' and sequence[index + 2] != 'P' and sequence[index + 3] != 'P'):
                    # only one proline (isolated)
                    flag.append(-1)
                elif (index > 2 and index < len(sequence) - 3 and
                    sequence[index - 1] != 'P' and sequence[index - 2] != 'P' and
                    sequence[index + 1] != 'P' and sequence[index + 2] != 'P'):
                    if sequence[index - 3] == 'P' or sequence[index + 3] == 'P':
                        # 3 res seperation
                        flag.append(100)
                else:
                    #multiple Prolines (cluster)
                    flag.append(1)
            else:
                # no prolines
                flag.append(0)
        
        # Update `phi0` and `k_dihedral` values based on proline and neighboring residues
        for i in range(len(sequence) - 3):
            at_1, at_2, at_3, at_4 = sequence[i:i + 4]
            
            # Default values for `phi0`, `k_dihedral`, and `periodicity`
            phi0 = phi_default
            k_dihedral = 0.0

            # Set `phi0` and `k_dihedral` according to the conditions
            if at_1 != 'P' and at_2 != 'P' and at_3 != 'P' and at_4 != 'P':
                # no prolines --> no dihedrals!
                phi0, k_dihedral = phi_default, 0.0 
            elif at_2 == 'P':
                if flag[i + 1] == 1:
                    # clustered prolines --> extend
                    phi0, k_dihedral = phi_extended, kextend
                elif flag[i + 1] == -1:
                    # isolated proline
                    phi0, k_dihedral = phi_default, kcompact
                elif flag[i + 1] == 100:
                    # 3 res seperation
                    phi0, k_dihedral = phi_extended, kwildcard
            elif at_3 == 'P' and at_2 != 'P':
                if flag[i + 2] in (1, 100):
                    phi0, k_dihedral = phi_extended, kextend_weak
                elif flag[i + 2] == -1:
                    phi0, k_dihedral = phi_default, kcompact_weak
            elif at_1 == 'P' and at_2 != 'P' and at_3 != 'P' and at_4 != 'P':
                if flag[i] in (1, 100):
                    phi0, k_dihedral = phi_extended, kextend_weak
                elif flag[i] == -1:
                    phi0, k_dihedral = phi_weak, kcompact_weak
            elif at_1 != 'P' and at_2 != 'P' and at_3 != 'P' and at_4 == 'P':
                if flag[i + 3] in (1, 100):
                    phi0, k_dihedral = phi_weak, kextend_weak
                elif flag[i + 3] == -1:
                    phi0, k_dihedral = phi_default, kcompact_weak
            elif at_1 == 'P' and at_2 != 'P' and at_3 != 'P' and at_4 == 'P':
                phi0, k_dihedral = phi_default, 0.4 * 4.2*2

            # Update two rows per dihedral: row with `periodicity = 1` and row with `periodicity = 3`
            # Index for `periodicity = 1`
            row_1_index = 2 * i
            new_dihedrals.at[row_1_index, 'phi0'] = phi0
            new_dihedrals.at[row_1_index, 'k_dihedral'] = round(k_dihedral,2)

            # Index for `periodicity = 3`
            row_3_index = 2 * i + 1
            new_dihedrals.at[row_3_index, 'phi0'] = 3 * phi0
            new_dihedrals.at[row_3_index, 'k_dihedral'] = round((k_dihedral / 2),2)

        # Filter out rows where `k_dihedral` is zero
        self.protein_dihedrals = new_dihedrals[new_dihedrals['k_dihedral'] != 0.0].reset_index(drop=True)

          
    # def parse_mol(self, sequence, get_native_pairs=True, frame=0, radius=0.1, bonded_radius=0.05, cutoff=0.6, box=None, 
    #               use_pbc=False, structured_ranges=[], mass_dict=_upPipi_mass_dict, charge_dict=_upPipi_charge_dict, 
    #               bonded_energy_scale=2.0, add_dyes=False,dyes_idx=[]):
    def parse_mol(self, sequence, get_native_pairs=True, frame=0, radius=0.1, bonded_radius=0.05, cutoff=0.6, box=None, 
                  use_pbc=False, structured_ranges=[], mass_dict=_upPipi_mass_dict, charge_dict=_upPipi_charge_dict, 
                  bonded_energy_scale=2.0, add_dyes=False,dyes_idx=[],n_dna=0,first_step=False):
        """
        Parse molecule.
        
        Parameters
        ----------
        sequence : str
            Amino acid sequence. If sequence is provided then the model treats it as an only disordered protein.
            Else, if sequence is None, then the model treats it as a structured protein with possible disordered regions.

        get_native_pairs : bool
            Whether to get native pairs from atomistic pdb with shadow algorithm. 
        
        frame : int
            Frame index to compute native configuration parameters for both CG and atomistic models. 
            
        radius : float or int
            Shadow algorithm radius. 
        
        bonded_radius : float or int
            Shadow algorithm bonded radius. 
        
        cutoff : float or int
            Shadow algorithm cutoff. 
        
        box : None or np.ndarray
        Specify box shape. 
        Note `use_pbc` = False is only compatible with orthogonal box. 
        If `use_pbc` = False, then set `box` as None. 
        If `use_pbc` = True, then `box` = np.array([lx, ly, lz, alpha1, alpha2, alpha3]). 
        
        use_pbc : bool
            Whether to use periodic boundary condition (PBC) for searching native pairs. 
        
        exclude12 : bool
            Whether to exclude nonbonded interactions between 1-2 atom pairs. 
        
        exclude13 : bool
            Whether to exclude nonbonded interactions between 1-3 atom pairs. 
        
        exclude14 : bool
            Whether to exclude nonbonded interactions between 1-4 atom pairs. 
        
        exclude_native_pairs : bool
            Whether to exclude nonbonded interactions between native pairs. 
        
        mass_dict : dict
            Mass dictionary. 
        
        charge_dict : dict
            Charge dictionary. 
        
        bonded_energy_scale : float or int
            Bonded energy additional scale factor to convert K/2 to K constant of angle, dihedrals and bonds. 
        """
        # set bonds, angles, and dihedrals
        if self.atomistic_pdb:
            print(f"Parsing Atomistic PDB: {self.atomistic_pdb}")
            # You can call shadow mapping, native pair detection, etc.
            # E.g., `self.native_pairs = find_ca_pairs_from_atomistic_pdb(self.atomistic_pdb, ...)`
        else:
            # print("No atomistic PDB provided. Proceeding with CA PDB only.")
            self.native_pairs = None

        # Initialize lists to hold bonds, angles, and dihedrals
        bonds, angles, dihedrals = [], [], []

        # if sequence is provided, then parse bonds, angles, and dihedrals based on the sequence
        # the model is treated as an -all disordered sequence 
        if not sequence is None:
            print('Parsing bonds, angles, and dihedrals based on the sequence.')
            n_main_chain_atoms = len(sequence)  # Length of the main chain before dyes are added

            # First Loop: Generate bonds, angles, and dihedrals for the main chain only (exclude dye indices)
            for atom1 in range(n_main_chain_atoms):
                chain1 = self.atoms.loc[atom1, 'chainID']
                if atom1 < n_main_chain_atoms - 1:
                    atom2 = atom1 + 1
                    chain2 = self.atoms.loc[atom2, 'chainID']
                    if chain1 == chain2:
                        # Add bond if within main chain
                        if [atom1, atom2] not in bonds:
                            bonds.append([atom1, atom2])
                if atom1 < n_main_chain_atoms - 2:
                    atom3 = atom1 + 2
                    chain3 = self.atoms.loc[atom3, 'chainID']
                    if (chain1 == chain2) and (chain1 == chain3):
                        # test_agnle = np.pi
                        angles.append([atom1, atom2, atom3, 2.27, 80.0])  # Main chain angle at 2.27 radians
                        # angles.append([atom1, atom2, atom3, test_agnle, 80.0])  # Main chain angle at 2.27 radians
                if atom1 < n_main_chain_atoms - 3:
                    atom4 = atom1 + 3
                    chain4 = self.atoms.loc[atom4, 'chainID']
                    if (chain1 == chain2) and (chain1 == chain3) and (chain1 == chain4):
                        dihedrals.append([atom1, atom2, atom3, atom4])

            # Adding dyes if needed
            if add_dyes:
                print('Adding dyes to the protein.')
                # add bonds then angles to first dye Alexa488
                bonds.append([dyes_idx[0], n_main_chain_atoms])
                bonds.append([n_main_chain_atoms, n_main_chain_atoms + 1])
                bonds.append([n_main_chain_atoms + 1, n_main_chain_atoms + 2])
                bonds.append([n_main_chain_atoms + 2, n_main_chain_atoms + 3])
                bonds.append([n_main_chain_atoms + 3, n_main_chain_atoms + 4])
                bonds.append([n_main_chain_atoms + 3, n_main_chain_atoms + 5])

                angles.append([dyes_idx[0], n_main_chain_atoms, n_main_chain_atoms + 1, 2.27, 80.0])
                angles.append([n_main_chain_atoms, n_main_chain_atoms + 1, n_main_chain_atoms + 2, 2.27, 80.0])
                # angles.append([n_main_chain_atoms + 1, n_main_chain_atoms + 2, n_main_chain_atoms + 3, 2.27, 80.0])
                angles.append([n_main_chain_atoms + 2, n_main_chain_atoms + 3, n_main_chain_atoms + 4, np.pi/2, 80.0])
                angles.append([n_main_chain_atoms + 2, n_main_chain_atoms + 3, n_main_chain_atoms + 5, np.pi/2, 80.0])
                angles.append([n_main_chain_atoms + 4, n_main_chain_atoms + 3, n_main_chain_atoms + 5, np.pi, 80.0])
                # add bonds & angles to first dye AF594
                bonds.append([dyes_idx[1], n_main_chain_atoms+6])
                bonds.append([n_main_chain_atoms+6, n_main_chain_atoms+7])
                bonds.append([n_main_chain_atoms+7, n_main_chain_atoms+8])
                bonds.append([n_main_chain_atoms+8, n_main_chain_atoms+9])
                bonds.append([n_main_chain_atoms+9, n_main_chain_atoms+10])
                bonds.append([n_main_chain_atoms+9, n_main_chain_atoms+11])
                bonds.append([n_main_chain_atoms+10, n_main_chain_atoms+12])
                bonds.append([n_main_chain_atoms+11, n_main_chain_atoms+13])

                angles.append([dyes_idx[1], n_main_chain_atoms+6, n_main_chain_atoms+7, 2.27, 80.0])
                angles.append([n_main_chain_atoms+6, n_main_chain_atoms+7, n_main_chain_atoms+8, 2.27, 80.0])
                # angles.append([n_main_chain_atoms+7, n_main_chain_atoms+8, n_main_chain_atoms+9, 2.653, 80.0])
                angles.append([n_main_chain_atoms+8, n_main_chain_atoms+9, n_main_chain_atoms+10, np.pi/2, 80.0])
                angles.append([n_main_chain_atoms+8, n_main_chain_atoms+9, n_main_chain_atoms+11, np.pi/2, 80.0])
                angles.append([n_main_chain_atoms+9, n_main_chain_atoms+10, n_main_chain_atoms+12, np.pi, 80.0])
                angles.append([n_main_chain_atoms+9, n_main_chain_atoms+11, n_main_chain_atoms+13, np.pi, 80.0])
                angles.append([n_main_chain_atoms+10, n_main_chain_atoms+9, n_main_chain_atoms+11, np.pi, 80.0])


            # Additional checks for duplicates without reordering bonds or angles
            # Remove duplicates by keeping the original order
            unique_bonds = []
            for bond in bonds:
                if bond not in unique_bonds:
                    unique_bonds.append(bond)
            bonds = unique_bonds

            unique_angles = []
            for angle in angles:
                if angle not in unique_angles:
                    unique_angles.append(angle)
            angles = unique_angles


            bonds, angles, dihedrals = np.array(bonds), np.array(angles), np.array(dihedrals)
            self.protein_angles = pd.DataFrame(angles, columns=['a1', 'a2', 'a3', 'theta0', 'k_angle'])
            self.protein_bonds = pd.DataFrame(bonds, columns=['a1', 'a2'])
            self.protein_bonds['r0'] = 0.38  # Set bond length to 3.8 Å universally
            self.protein_bonds['k_bond'] = 4000 * bonded_energy_scale  # Bond force constant
            for i, row in self.atoms.iterrows():
                # print(row['resname'])
                self.atoms.loc[i, 'mass'] = mass_dict[row['resname']]
                self.atoms.loc[i, 'charge'] = charge_dict[row['resname']] # if not row['resname'] == 'HIE' else 'HIP']

        if sequence is None: # this means that the model has both structured and disordered regions
                # set bonds, angles, and dihedrals
            print('Parsing bonds, angles, and dihedrals based on the structured and disordered regions.')
            if len(structured_ranges) > 0:
                # Load the PDB structure and create DataFrames for bonds, angles, and dihedrals
                if not first_step:
                    self.protein_bonds = pd.read_csv('tmp_protein_bonds.csv')
                    self.protein_angles = pd.read_csv('tmp_protein_angles.csv')
                    self.protein_dihedrals = pd.read_csv('tmp_protein_dihedrals.csv')
                    self.native_pairs = pd.read_csv('tmp_native_pairs.csv')
                    self.protein_repulsions = pd.read_csv('tmp_protein_repulsions.csv')
                    # self.atoms = pd.read_csv('tmp_atoms.csv')
                 
                else:
                    traj = mdtraj.load_pdb(self.pdb)
                    # for atom in traj.topology.atoms:
                    #     print(f"Atom {atom.name} (index {atom.index}) - Residue: {atom.residue.name}{atom.residue.index}, Chain: {atom.residue.chain.index}")


                    # make an ordered list of bonds first (no ranges required)
                    # then make an ordered list of angles (requires ranges: if in structured region then use mdtraj angle, else 2.270 stndard for disordered regions)
                    # then make an ordered list of dihedrals (requires ranges: if in structured region then use mdtraj dihedral, else no dihdedral)
                    # then include native bonds only if in ranges
                    # then update exclusions except 1-2 add also  all combinations of pairs in the structured regions
                    n_atoms = len(self.atoms.index)
                    for atom1 in range(n_atoms):  # safer loop bound
                        atom2 = atom1 + 1
                        if atom2 < n_atoms:
                            chain1 = traj.topology.atom(atom1).residue.chain.index
                            chain2 = traj.topology.atom(atom2).residue.chain.index

                            if chain1 == chain2:
                                # print([atom1, atom2, 0.38, 4000 * bonded_energy_scale])
                                bonds.append([atom1, atom2, 0.38, 4000 * bonded_energy_scale])

                        atom3 = atom2 + 1
                        
                        if atom3 < n_atoms:
                            chain3 = traj.topology.atom(atom3).residue.chain.index
                            # check range of atructured protein and compute angle and make constant larger
                            # for instance if structured_ranges = [[221, 318], [135, 144]] then compute angles only if atom1, atom2 and atom3 are between 221 and 318 or 135 and 144
                            # if not then set the angle to 2.27
                            angle_updated = False
                            for pair in structured_ranges:
                                if atom1 >= pair[0] and atom1 <= pair[1] and atom2 >= pair[0] and atom2 <= pair[1] and atom3 >= pair[0] and atom3 <= pair[1] and chain1 == chain2 == chain3:
                                    theta = mdtraj.compute_angles(traj, np.array([[atom1, atom2, atom3]]), periodic=use_pbc)[frame]
                                    theta = theta[0]
                                    # found a pair fits so update and break
                                    angles.append([atom1, atom2, atom3, theta, 40*4.2*bonded_energy_scale])
                                    angle_updated = True
                                    break
                            if not angle_updated:
                                # disordered regions
                                angles.append([atom1, atom2, atom3, 2.27, 40*bonded_energy_scale])

                        atom4 = atom3 + 1
                        
                        if atom4 < n_atoms:
                            chain4 = traj.topology.atom(atom4).residue.chain.index
                            # dihedral is updated only for structured regions
                            for pair in structured_ranges:
                                if atom1 >= pair[0] and atom1 <= pair[1] and atom2 >= pair[0] and atom2 <= pair[1] and atom3 >= pair[0] and atom3 <= pair[1] and atom4 >= pair[0] and atom4 <= pair[1] and chain1 == chain2 == chain3 == chain4:
                                    phi = mdtraj.compute_dihedrals(traj, np.array([[atom1, atom2, atom3, atom4]]), periodic=use_pbc)[frame]
                                    dihedral = phi[0]

                                    dihedrals.append([atom1, atom2, atom3, atom4, 1, dihedral + np.pi, 8.4])
                                    dihedrals.append([atom1, atom2, atom3, atom4, 3, 3*(dihedral+np.pi), 4.2])
                                    break
                    # update dataframes

                    bonds, angles, dihedrals = np.array(bonds), np.array(angles), np.array(dihedrals)
                    self.protein_bonds = pd.DataFrame(bonds, columns=['a1', 'a2', 'r0', 'k_bond'])
                    #print
                    # print(self.protein_bonds)
                    self.protein_angles = pd.DataFrame(angles, columns=['a1', 'a2', 'a3', 'theta0', 'k_angle'])
                    # print(self.protein_angles)
                    self.protein_dihedrals = pd.DataFrame(dihedrals, columns=['a1', 'a2', 'a3', 'a4', 'periodicity', 'phi0', 'k_dihedral'])
                    # print(self.protein_dihedrals)
                    # update native pairs:
                    if get_native_pairs and self.atomistic_pdb:
                        print('Get native pairs with shadow algorithm.')
                        # if fixed_protein is not None:
                        #     self.atomistic_pdb = fixed_protein
                        self.native_pairs = find_ca_pairs_from_atomistic_pdb(self.atomistic_pdb, frame, radius, bonded_radius, 
                                                                            cutoff, box, use_pbc)
                        self.native_pairs.loc[:, 'epsilon'] = 4.2 #2*4.2 #*2  # Convert kcal/mol to kJ/mol, K/2 to K
                        # self.native_pairs.to_csv('test_native_pairs_before.csv')
                        # if a1 or a2 indices of native pairs are not in structured ranges then remove them
                        # for pair in structured_ranges:
                        #     condition = self.native_pairs[~(self.native_pairs['a1'].between(pair[0], pair[1])) & ~(self.native_pairs['a2'].between(pair[0], pair[1]))].index
                        #     self.native_pairs.drop(condition, inplace=True)
                        # Keep only pairs where BOTH a1 and a2 are in the SAME structured range
                        # filtered_pairs = []
                        # for pair in structured_ranges:
                        #     subset = self.native_pairs[
                        #         (self.native_pairs['a1'].between(pair[0], pair[1])) &
                        #         (self.native_pairs['a2'].between(pair[0], pair[1]))  # Ensure a1 and a2 are BOTH within the same range
                        #     ]
                        #     filtered_pairs.append(subset)
                        filtered_pairs = []

                        # 1. Pairs within each range
                        for start, end in structured_ranges:
                            subset = self.native_pairs[
                                self.native_pairs['a1'].between(start, end) &
                                self.native_pairs['a2'].between(start, end)
                            ]
                            filtered_pairs.append(subset)

                        # 2. Pairs between different ranges
                        for (start1, end1), (start2, end2) in itertools.combinations(structured_ranges, 2):
                            # a1 in range1, a2 in range2
                            subset1 = self.native_pairs[
                                self.native_pairs['a1'].between(start1, end1) &
                                self.native_pairs['a2'].between(start2, end2)
                            ]
                            # a1 in range2, a2 in range1
                            subset2 = self.native_pairs[
                                self.native_pairs['a1'].between(start2, end2) &
                                self.native_pairs['a2'].between(start1, end1)
                            ]
                            filtered_pairs.extend([subset1, subset2])

                        # Merge all results into one DataFrame
                        filtered_pairs_df = pd.concat(filtered_pairs).drop_duplicates().reset_index(drop=True)

                        # Combine all valid structured pairs
                        self.native_pairs = pd.concat(filtered_pairs, ignore_index=True)
                        # print(f"dihedrals: {self.protein_dihedrals}")
                        # print(f"anges : {self.protein_angles}")
                        # print(f"bonds: {self.protein_bonds}")
                        
                        self.protein_dihedrals.to_csv('tmp_protein_dihedrals.csv', index=False)
                        self.protein_angles.to_csv('tmp_protein_angles.csv', index=False)
                        self.protein_bonds.to_csv('tmp_protein_bonds.csv', index=False)
                        self.native_pairs.to_csv('tmp_native_pairs.csv', index=False)
                        native_set = set(map(tuple, self.native_pairs[['a1', 'a2']].values))

                        repulsions = []
                        for pair in structured_ranges:
                            for i in range(pair[0],pair[1]):
                                for j in range(i+1,pair[1]+1):
                                    # note exclusions i+1,2 always apply so do not add repulsions
                                    if (i, j) not in native_set and j>i+2:
                                        repulsions.append([i, j, 4.2, 0.4])
                        repulsions = np.array(repulsions)
                        self.protein_repulsions = pd.DataFrame(repulsions, columns=['a1', 'a2', 'epsilon', 'sigma'])
                        self.protein_repulsions.to_csv('tmp_protein_repulsions.csv', index=False)


                        
                        # self.atoms.to_csv('tmp_atoms.csv', index=False)

                    # print(f"Filtered native pairs: {self.native_pairs} pairs found in structured ranges.")
                    # Save filtered native pairs
                    # self.native_pairs.to_csv('test_native_pairs.csv', index=False)
                
            else:
                raise ValueError('No structured ranges provided. Please provide structured ranges for the protein ordered parts.')
            
            for i, row in self.atoms.iterrows():
                # print(row['resname'])
                self.atoms.loc[i, 'mass'] = mass_dict[row['resname']]
                self.atoms.loc[i, 'charge'] = charge_dict[row['resname']]
    
class UpPipiDNAParser(object):
    """
    DNA parser from de Pablo's modeling.
    """
    def __init__(self,periodic=False):
        "initialization"
        self.periodic = self.periodic = periodic
        # self.pdb = cg_pdb
        # self.atoms = helper_functions.parse_pdb(cg_pdb)
        # if default_parse:
        #     # print('Parse molecule with default settings.')
        #     self.parse_mol()
    def __repr__(self):
        return f'3SPN2 DNA object ({len(self.atoms)} atoms)'
        # print the sequence and the identity of the DNA object
    def getSequences(self):
        _dnaResidues = ['DA', 'DC', 'DT', 'DG']
        """ Returns the DNA sequence as a Pandas Series. The index of the Series is (Chain, resid)"""
        dna_data = self.atoms[self.atoms.resname.isin(_dnaResidues)].copy()
        sequences = {}
        for c, chain in dna_data.groupby('chainID'):
            chain = chain.copy()
            resix = chain.resSeq
            res_unique = resix.unique()
            # chain['resID'] = resix.replace(dict(zip(res_unique, range(len(res_unique)))))
            sequences.update({(c, i): r.iloc[0]['resname'][1] for i, r in chain.groupby('resSeq')})
        self.sequence = pd.Series(sequences)
        return self.sequence
    
    def assign_mass_to_DNA_atoms(self):
        mass_table = {
            # Coarse-grained bead types (overwrite if needed)
            'A': 135.13,   # Adenine-like base
            'C': 111.10,   # Cytosine
            'G': 151.13,   # Guanine
            'T': 126.11,   # Thymine
            'U': 112.09,   # Uracil
            'P': 30.974,   # Phosphate bead
            'S': 100.0,    # Sugar bead (arbitrary or CG estimate)
        }
        def get_mass(row):
            # Try type first (specific CG bead)
            if pd.notnull(row.get('type')) and row['type'] in mass_table:
                return mass_table[row['type']]
            # Fallback to atomic element
            elif pd.notnull(row.get('element')) and row['element'] in mass_table:
                return mass_table[row['element']]
            else:
                return 0.0  # Default for unknown
        self.atoms['mass'] = self.atoms.apply(get_mass, axis=1)
        print(f"Assigned masses to DNA atoms based on type or element. Total atoms: {len(self.atoms)}")
            
    def parseConfigurationFile(self, configuration_file=__location__ /'3SPN2.conf'):
        """Reads the configuration file for the forcefield. The default configuration file is 3SPN2.conf
        and it contains most of the parameters used in the simulation."""
        self.configuration_file = configuration_file
        config = configparser.ConfigParser()
        config.read(configuration_file)

        # Parse all sections of the configuration file
        self.config = {}
        for c in config.sections():
            self.config.update({c: parseConfigTable(config[c])})

        # Assign main sections to variables
        self.particle_definition = self.config['Particles']
        self.bond_definition = self.config['Bonds']
        self.angle_definition = self.config['Harmonic Angles']
        self.dihedral_definition = self.config['Dihedrals']
        self.stacking_definition = self.config['Base Stackings']
        self.pair_definition = self.config['Base Pairs']
        self.cross_definition = self.config['Cross Stackings']
    
    def to_pdb(self, pdb_file):
        writePDB(self.atoms,pdb_file)

    def computeGeometry(self, sequence=None, atomistic_template=None, Coarse_template=None):
        """ This function requires X3DNA. It returns a pdb table containing the expected DNA structure"""
        #print("Computing geometry")
        _complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        pair = self.config['Base Pair Geometry']
        step = self.config['Base Step Geometry']
        pair.index = pair['stea']
        step.index = step['stea'] + step['steb']
        data = []
        _s = None
        if sequence is None:
            sequence = self.getSequences()
        seq = ''.join(sequence.values)
        for s in seq:
            pair_s = pair.loc[s, ['shear', 'stretch', 'stagger', 'buckle', 'propeller', 'opening']]
            if _s:
                step_s = step.loc[_s + s, ['shift', 'slide', 'rise', 'tilt', 'roll', 'twist']]
            else:
                step_s = (step.loc['AA', ['shift', 'slide', 'rise', 'tilt', 'roll', 'twist']] + 100) * 0
            data += [pd.concat([pd.Series([f'{s}-{_complement[s]}'], index=['Sequence']), pair_s, step_s])]
            _s = s
        data = pd.concat(data, axis=1).T
        new_orien = np.eye(3)
        new_pos = np.zeros(3)

        forward_strand=[]
        reverse_strand=[]
        xyz = pd.read_csv(__location__/'DNA_atomic.csv')

        for row in data.itertuples():
            base1 = row.Sequence[0]
            base2 = row.Sequence[-1]
            base_parameters = np.array(row[2:8])
            step_parameters = np.array(row[8:16])
            
            base_parameters[3:]*=np.pi/180
            step_parameters[3:]*=np.pi/180
            
            t=Transform(*base_parameters)

            b1 = xyz[xyz['base']==base1].copy()
            b2 = xyz[xyz['base']==base2].copy()
            
            xyz1=b1[['x','y','z']].copy()
            xyz1 = np.dot(b1[['x','y','z']],t.full_rotation.T)+t.full_displacement
            xyz1 = np.dot((xyz1-t.half_displacement),t.half_rotation)
            
            xyz2 = b2[['x','y','z']].copy()
            xyz2[['y','z']]=-xyz2[['y','z']]
            xyz2 = np.dot((xyz2-t.half_displacement),t.half_rotation)
            
            # Step parameters
            t=Transform(*step_parameters)
            new_pos+=np.dot(t.full_displacement,new_orien)
            new_orien=np.dot(t.full_rotation.T,new_orien)
            
            xyz1 = np.dot(xyz1,new_orien)+new_pos
            xyz2 = np.dot(xyz2,new_orien)+new_pos
            
            b1[['x','y','z']] = xyz1
            b2[['x','y','z']] = xyz2
            
            for b in [b1,b2]:
                b['recname']='ATOM'
                b['resname']='D'+b['base']
                b['occupancy']=1.00
                b['tempFactor']=1.00
                b['element']=b['name'].str[0]

            b1['resSeq']=row[0]+1
            b2['resSeq']=len(data)-row[0]

            b1['chainID']='A'
            b2['chainID']='B'

            forward_strand=forward_strand + [b1]
            reverse_strand=[b2] + reverse_strand
            

        template=pd.concat(forward_strand+reverse_strand)
        template.reindex()
        template['serial']=template.index+1
        self.template=template
        if atomistic_template:
            writePDB(template,pdb_file=atomistic_template)
        
        template = self.CoarseGrain(template)
        if Coarse_template:
            writePDB(template,pdb_file=Coarse_template)
        
        try:
            self.atoms
        except AttributeError:
            return template
        
        template = template[template['chainID'] == 'A']
        original = self.atoms.copy()
        original.index = original['chainID'].astype(str) + '_' + original['resSeq'].astype(str) + '_' + original['name']
        ii = []
        for i, r in template.iterrows():
            name = r['name']
            seq_template = r['resname'][1:]
            j = r['resSeq'] - 1
            seq_seq = self.sequence.iloc[j]
            assert seq_seq == seq_template
            chain, resseq = self.sequence.index[j]
            ii += [f'{chain}_{resseq}_{name}']
        template.index = ii
        merge = pd.merge(original, template, left_index=True, right_index=True, how='left', suffixes=['_old', ''])
        original[['x', 'y', 'z']] = merge[['x', 'y', 'z']]
        original.index = self.atoms.index
        return original
    
    def computeTopology(self, template_from_X3DNA=True):
        """ Creates tables of bonds, angles and dihedrals with their respective parameters (bonded interactions).
        3SPN2.C requires a template structure to calculate the equilibrium bonds, angles and dihedrals.
        If template_from_structure is True, it will try to compute the equilibrium geometry using X3DNA.
        If template_from_structure is False, then the initial structure is expected to be the equilibrium geometry"""
        # Parse configuration file if not already done
        try:

            self.bond_definition
        except AttributeError:
            self.parseConfigurationFile()

        DNAtype = self.DNAtype
        if DNAtype not in self.angle_definition['DNA'].unique():
            raise ValueError("DNATypeError")

        # Rewrite index in case it is not ordered
        self.atoms.index = range(len(self.atoms))

        # Compute B_curved geometry if needed
        if DNAtype == 'B_curved' and template_from_X3DNA:
            self.template_atoms = self.computeGeometry()
        else:
            self.template_atoms = self.atoms
        # Make an index to build the topology
        index = {}
        cr_list = set()  # Chain residue list
        for i, atom in self.atoms.iterrows():
            index.update({(atom['chainID'], atom['resSeq'], atom['name']): i})
            cr_list.update([(atom['chainID'], atom['resSeq'])])
        cr_list = list(cr_list)
        cr_list.sort()
        # max_chain = self.atoms['chain'].max()
        # max_residue = self.atoms['resSeq'].max()
        assert len(index) == len(self.atoms), 'Atom index was repeated'

        # Select ADNA bond definitions

        bond_types = self.bond_definition[self.bond_definition['DNA'] == DNAtype]
        angle_types = self.angle_definition[self.angle_definition['DNA'] == DNAtype]
        stacking_types = self.stacking_definition[self.stacking_definition['DNA'] == DNAtype]
        dihedral_types = self.dihedral_definition[self.dihedral_definition['DNA'] == DNAtype]
        # print(bond_types)
        # print(index)
        # Make a table with bonds
        data = []
        for i, ftype in bond_types.iterrows():
            # print(bond_type)
            ai = ftype['i']
            aj = ftype['j']
            s1 = ftype['s1']
            for c, r in cr_list:
                k1 = (c, r, ai)
                k2 = (c, r + s1, aj)
                if k1 in index and k2 in index:
                    data += [[i, index[k1], index[k2]]]
        data = pd.DataFrame(data, columns=['name', 'aai', 'aaj'])
        self.bonds = data.merge(bond_types, left_on='name', right_index=True)

        if DNAtype == 'B_curved':
            # Make default distances the same as the initial distance
            x1 = self.template_atoms.loc[self.bonds['aai']][['x', 'y', 'z']]
            x2 = self.template_atoms.loc[self.bonds['aaj']][['x', 'y', 'z']]
            self.bonds['r0'] = np.diag(sdist.cdist(x1, x2))/10

        # Make a table with angles
        data = []
        base = self.atoms['resname'].str[1:2]
        for i, ftype in angle_types.iterrows():
            # if ftype.name != 37:
            #    continue
            # print(bond_type)
            ai = ftype['i']
            aj = ftype['j']
            ak = ftype['k']
            s1 = ftype['s1']
            s2 = ftype['s2']
            b1 = ftype['Base1']
            b2 = ftype['Base2']
            sb = ftype['sB']
            for c, r in cr_list:
                # print(ftype)
                k1 = (c, r, ai)
                k2 = (c, r + s1, aj)
                k3 = (c, r + s2, ak)
                k4 = (c, r + sb, 'S')
                if (
                    k1 in index
                    and k2 in index
                    and k3 in index
                    and k4 in index
                    and (b1 == '*' or base[index[k1]] == b1)
                    and (b2 == '*' or base[index[k4]] == b2)
                ):
                    data += [[i, index[k1], index[k2], index[k3], index[k4], sb]]
        data = pd.DataFrame(data, columns=['name', 'aai', 'aaj', 'aak', 'aax', 'sB'])
        self.angles = data.merge(angle_types, left_on='name', right_index=True)

        if DNAtype == 'B_curved':
            # Make initial angles the default angles
            v1 = self.template_atoms.loc[self.angles['aai']].reset_index()[['x', 'y', 'z']]
            v2 = self.template_atoms.loc[self.angles['aaj']].reset_index()[['x', 'y', 'z']]
            v3 = self.template_atoms.loc[self.angles['aak']].reset_index()[['x', 'y', 'z']]
            a = v1 - v2
            a = np.array(a) / np.linalg.norm(a, keepdims=True, axis=1, )
            b = v3 - v2
            b = np.array(b) / np.linalg.norm(b, keepdims=True, axis=1, )
            self.angles['t0'] = np.arccos(np.einsum('ij,ij->i', a, b)) / np.pi * 180

        # Make a table with stackings
        data = []
        for i, ftype in stacking_types.iterrows():
            # print(bond_type)
            ai = ftype['i']
            aj = ftype['j']
            ak = ftype['k']
            s1 = ftype['s1']
            s2 = ftype['s2']
            for c, r in cr_list:
                k1 = (c, r, ai)
                k2 = (c, r + s1, aj)
                k3 = (c, r + s2, ak)
                if k1 in index and k2 in index and k3 in index:
                    data += [[i, index[k1], index[k2], index[k3]]]
        data = pd.DataFrame(data, columns=['name', 'aai', 'aaj', 'aak'])
        self.stackings = data.merge(stacking_types, left_on='name', right_index=True)

        # Make a table with dihedrals
        data = []
        for i, ftype in dihedral_types.iterrows():
            # print(bond_type)
            ai = ftype['i']
            aj = ftype['j']
            ak = ftype['k']
            al = ftype['l']
            s1 = ftype['s1']
            s2 = ftype['s2']
            s3 = ftype['s3']
            for c, r in cr_list:
                k1 = (c, r, ai)
                k2 = (c, r + s1, aj)
                k3 = (c, r + s2, ak)
                k4 = (c, r + s3, al)
                if k1 in index and k2 in index and k3 in index and k4 in index:
                    data += [[i, index[k1], index[k2], index[k3], index[k4]]]
        data = pd.DataFrame(data, columns=['name', 'aai', 'aaj', 'aak', 'aal'])
        self.dihedrals = data.merge(dihedral_types, left_on='name', right_index=True)

        if DNAtype == 'B_curved':
            # Make initial dihedrals the default dihedrals

            a1 = self.template_atoms.loc[self.dihedrals['aai']].reset_index()[['x', 'y', 'z']]
            a2 = self.template_atoms.loc[self.dihedrals['aaj']].reset_index()[['x', 'y', 'z']]
            a3 = self.template_atoms.loc[self.dihedrals['aak']].reset_index()[['x', 'y', 'z']]
            a4 = self.template_atoms.loc[self.dihedrals['aal']].reset_index()[['x', 'y', 'z']]

            b1 = np.array(a2 - a1)
            b2 = np.array(a3 - a2)
            b3 = np.array(a4 - a3)

            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)

            n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
            n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
            b2 /= np.linalg.norm(b2, axis=1, keepdims=True)

            m1 = np.cross(n1, b2)
            x = np.einsum('ij,ij->i', n1, n2)
            y = np.einsum('ij,ij->i', m1, n2)

            d = np.arctan2(y, x) / np.pi * 180
            self.dihedrals['t0'] = -d - 180

    def writePDB(self, pdb_file='clean.pdb'):
        # Compute element fields
        element_ix = {'P': 'P', 'S': 'H', 'A': 'N', 'T': 'S', 'C': 'O', 'G': 'C'}  # Elements choosen to keep VMD colors
        self.atoms.loc[:, 'element'] = [element_ix[atomType] for atomType in self.atoms['name']]
        
        self.pdb_file = writePDB(self.atoms,pdb_file)
        return self.pdb_file

    @classmethod
    def fromCoarsePDB(cls, pdb_file, dna_type='B_curved', template_from_X3DNA=True, compute_topology=True):
        """Initializes a DNA object from a pdb file containing the Coarse Grained atoms"""
        self = cls()

        self.atoms = parsePDB(pdb_file)
        self.atoms.loc[:, 'type'] = self.atoms['name']
        # Initialize the system from the pdb
        self.DNAtype = dna_type
        if compute_topology:
            self.parseConfigurationFile()
            self.computeTopology(template_from_X3DNA=template_from_X3DNA)
        self.pdb_file = pdb_file
        return self
    
    def pdb2table(pdb):
        """ Parses a pdb in the openmm format and outputs a table that contains all the information
        on a pdb file """
        cols = ['recname', 'serial', 'name', 'altLoc',
                'resname', 'chainID', 'resSeq', 'iCode',
                'x', 'y', 'z', 'occupancy', 'tempFactor',
                'element', 'charge']
        data = []
        for atom, pos in zip(pdb.topology.atoms(), pdb.positions):
            residue = atom.residue
            chain = residue.chain
            pos = pos.value_in_unit(unit.angstrom)
            data += [dict(zip(cols, ['ATOM', int(atom.id), atom.name, '',
                                    residue.name, chain.id, int(residue.id), '',
                                    pos[0], pos[1], pos[2], 0, 0,
                                    atom.element.symbol, '']))]
        atom_list = pd.DataFrame(data)
        atom_list = atom_list[cols]
        atom_list.index = atom_list['serial']
        return atom_list

    @classmethod
    def fromPDB(cls, pdb_file, dna_type='B_curved', template_from_X3DNA=True, output_pdb='clean.pdb', compute_topology=True, first_step=True):
        """Creates a DNA object from a complete(atomistic) pdb file"""
        self = cls()
        if first_step:
            pdb = fixPDB(pdb_file)
            pdb_table = pdb2table(pdb)

            self.atoms = self.CoarseGrain(pdb_table)
            self.atoms.to_csv('tmp_DNA_atoms.csv',index=False)
        else:
            self.atoms = pd.read_csv('tmp_DNA_atoms.csv')
        self.DNAtype = dna_type
        if compute_topology:
            self.parseConfigurationFile()
            self.computeTopology(template_from_X3DNA=template_from_X3DNA)
        self.writePDB(output_pdb)
        #self.atomistic_model=temp
        return self

    @staticmethod
    def CoarseGrain(pdb_table, rna=False):
        """ Selects DNA atoms from a pdb table and returns a table containing only the coarse-grained atoms for 3SPN2"""
        masses = {"H": 1.00794, "C": 12.0107, "N": 14.0067, "O": 15.9994, "P": 30.973762, }
        CG = {"O5\'": 'P', "C5\'": 'S', "C4\'": 'S', "O4\'": 'S', "C3\'": 'S', "O3\'": 'P',
              "C2\'": 'S', "C1\'": 'S', "O5*": 'P', "C5*": 'S', "C4*": 'S', "O4*": 'S',
              "C3*": 'S', "O3*": 'P', "C2*": 'S', "C1*": 'S', "N1": 'B', "C2": 'B', "O2": 'B',
              "N2": 'B', "N3": 'B', "C4": 'B', "N4": 'B', "C5": 'B', "C6": 'B', "N9": 'B',
              "C8": 'B', "O6": 'B', "N7": 'B', "N6": 'B', "O4": 'B', "C7": 'B', "P": 'P',
              "OP1": 'P', "OP2": 'P', "O1P": 'P', "O2P": 'P', "OP3": 'P', "HO5'": 'P',
              "H5'": 'S', "H5''": 'S', "H4'": 'S', "H3'": 'S', "H2'": 'S', "H2''": 'S',
              "H1'": 'S', "H8": 'B', "H61": 'B', "H62": 'B', 'H2': 'B', 'H1': 'B', 'H21': 'B',
              'H22': 'B', 'H3': 'B', 'H71': 'B', 'H72': 'B', 'H73': 'B', 'H6': 'B', 'H41': 'B',
              'H42': 'B', 'H5': 'B', "HO3'": 'P'}
        if rna:
            CG.update({"HO2\'": 'S', "O2\'": 'S'})
        cols = ['recname', 'serial', 'name', 'altLoc',
                'resname', 'chainID', 'resSeq', 'iCode',
                'x', 'y', 'z', 'occupancy', 'tempFactor',
                'element', 'charge', 'type']
        temp = pdb_table.copy()

        # Select DNA residues
        if rna:
            temp = temp[temp['resname'].isin(['A', 'U', 'G', 'C'])]
        else:
            temp = temp[temp['resname'].isin(['DA', 'DT', 'DG', 'DC'])]

        # Group the atoms by sugar, phosphate or base
        temp['group'] = temp['name'].replace(CG)
        temp = temp[temp['group'].isin(['P', 'S', 'B'])]

        # Move the O3' to the next residue
        for c in temp['chainID'].unique():
            sel = temp.loc[(temp['name'] == "O3\'") & (temp['chainID'] == c), "resSeq"]
            temp.loc[(temp['name'] == "O3\'") & (temp['chainID'] == c), "resSeq"] = list(sel)[1:] + [-1]
            sel = temp.loc[(temp['name'] == "O3\'") & (temp['chainID'] == c), "resname"]
            temp.loc[(temp['name'] == "O3\'") & (temp['chainID'] == c), "resname"] = list(sel)[1:] + ["remove"]
        #temp = temp[temp['resSeq'] > 0]
        temp = temp[temp['resname'] != 'remove']

        # Calculate center of mass
        temp['element'] = temp['element'].str.strip()
        temp['mass'] = temp.element.replace(masses).astype(float)
        temp[['x', 'y', 'z']] = (temp[['x', 'y', 'z']].T * temp['mass']).T[['x', 'y', 'z']]
        temp = temp[temp['element'] != 'H']  # Exclude hydrogens
        Coarse = temp.groupby(['chainID', 'resSeq', 'resname', 'group']).sum().reset_index()
        Coarse[['x', 'y', 'z']] = (Coarse[['x', 'y', 'z']].T / Coarse['mass']).T[['x', 'y', 'z']]

        # Set pdb columns
        Coarse['recname'] = 'ATOM'
        Coarse['name'] = Coarse['group']
        Coarse['altLoc'] = ''
        Coarse['iCode'] = ''
        Coarse['charge'] = ''
        # Change name of base to real base
        mask = (Coarse.name == 'B')
        Coarse.loc[mask, 'name'] = Coarse[mask].resname.str[-1]  # takes last letter from the residue name
        Coarse['type'] = Coarse['name']
        # Set element (depends on base)
        if rna:
            Coarse['name'] = Coarse['name'].replace({'S', 'Sr'})
        Coarse['element'] = Coarse['name'].replace({'P': 'P', 'S': 'H', 'Sr': 'D',
                                                    'A': 'N', 'T': 'S', 'U': 'S', 'G': 'C', 'C': 'O'})
        # Remove P from the beginning
        drop_list = []
        for chain in Coarse.chainID.unique():
            sel = Coarse[Coarse.chainID == chain]
            drop_list += list(sel[(sel.resSeq == sel.resSeq.min()) & sel['name'].isin(['P'])].index)
        Coarse = Coarse.drop(drop_list)

        # Renumber
        Coarse.index = range(len(Coarse))
        Coarse['serial'] = Coarse.index
        return Coarse[cols]


    @classmethod
    def fromSequence(cls, sequence, dna_type='B_curved', output_pdb='clean.pdb', compute_topology=True,atomistic_template='atomistic_dna'):
        """ Initializes a DNA object from a DNA sequence """
        self = cls()
        self.parseConfigurationFile()
        sequence = pd.Series([a for a in sequence], index=[('A', i) for i in range(len(sequence))])
        # Make a possible structure
        self.computeGeometry(sequence, atomistic_template=atomistic_template)
        self.DNAtype=dna_type

        # Make a clean pdb file
        self = self.fromPDB(atomistic_template, dna_type=dna_type, output_pdb=output_pdb,
                            compute_topology=compute_topology)
        return self

    @classmethod
    def fromXYZ(cls, xyz_file, dnatype='B_curved', template_from_X3DNA=True, output_pdb='clean.pdb', compute_topology=True):
        """ Initializes DNA object from xyz file (as seen on the examples) """
        # Parse the file
        self = cls()
        self.atoms = pd.read_csv(xyz_file, delim_whitespace=True, skiprows=2,
                                     names=['name', 'x', 'y', 'z'])

        # Compute residues and chains
        residue = 0
        residues = []
        chain = 0
        chains = []
        sugar = True
        for t in self.atoms['name']:
            if t == 'P':
                residue += 1
                sugar = False
            elif t == 'S':
                if sugar:
                    residue += 1
                    chain += 1
                sugar = True
            residues += [residue]
            chains += [chain]
        self.atoms['resSeq'] = residues
        self.atoms['chainID'] = chains

        # compute resid and resname fields
        res_ix = {}
        # min_res = self.atoms.groupby('chain')['resSeq'].min()
        # max_res = self.atoms.groupby('chain')['resSeq'].max()
        for i, res in self.atoms[~self.atoms['name'].isin(['S', 'P'])].iterrows():
            resname = 'D' + res['name']
            # if res['resSeq'] == min_res[res['chain']]:
            #    resname += 'i'
            # if res['resSeq'] == max_res[res['chain']]:
            #    resname += 'f'
            res_ix.update({(res['chainID'], res['resSeq']): resname})
        self.atoms['resname'] = [res_ix[(r['chainID'], r['resSeq'])] for i, r in self.atoms.iterrows()]
        self.DNAtype = dnatype
        if compute_topology:
            self.parseConfigurationFile()
            self.computeTopology(template_from_X3DNA=template_from_X3DNA)
        self.writePDB(output_pdb)
        return self


    def parse_mol(self,mass_dict=_upPipi_mass_dict, charge_dict=_upPipi_charge_dict, 
                  bonded_energy_scale=2.0):
        """
        Parse molecule. 
        
        Parameters
        ----------
        mass_dict : dict
            Mass dictionary. 
        
        charge : float or int
            Nucleotide charge. 
        
        """
        n_atoms = len(self.atoms.index)
        # Initialize lists to hold bonds and angles
        bonds, angles = [], []

        # Loop through the polyphosphate length
        for i in range(n_atoms):
            atom1 = i
            atom2 = i + 1
            if atom2 < n_atoms:
                bonds.append([atom1, atom2, 0.27, 4000 * bonded_energy_scale])
            atom3 = atom2 + 1
            if atom3 < n_atoms:
                angles.append([atom1, atom2, atom3, 2.288, 80.0])

        # update dataframes
        bonds, angles = np.array(bonds), np.array(angles)
        self.polyphosphate_bonds = pd.DataFrame(bonds, columns=['a1', 'a2', 'r0', 'k_bond'])
        self.polyphosphate_angles = pd.DataFrame(angles, columns=['a1', 'a2', 'a3', 'theta0', 'k_angle'])
        # self.polyphosphate_angles.to_csv('test_anglesP.csv')
        # self.polyphosphate_bonds.to_csv('test_bondsP.csv')
        #update mass and charge
        for i in range(n_atoms):
            self.atoms.loc[i, 'mass'] = mass_dict['PO4']
            self.atoms.loc[i, 'charge'] = charge_dict['PO4']

class UpPipiPolyPhosphateParser(object):
    """
    Mpipi polyphosphate parser.
    """
    def __init__(self, cg_pdb, default_parse=True):
        """
        Initialize a polyphosphate with Mpipi model. 
        
        Parameters
        ----------
        length : int
            Polyphosphate length. 
        
        default_parse : bool
            Whether to parse with default settings. 
        
        """
        self.pdb = cg_pdb
        self.atoms = helper_functions.parse_pdb(cg_pdb)
        if default_parse:
            # print('Parse molecule with default settings.')
            self.parse_mol()

    def parse_mol(self,mass_dict=_upPipi_mass_dict, charge_dict=_upPipi_charge_dict, 
                  bonded_energy_scale=2.0):
        """
        Parse molecule. 
        
        Parameters
        ----------
        mass_dict : dict
            Mass dictionary. 
        
        charge : float or int
            Nucleotide charge. 
        
        """
        n_atoms = len(self.atoms.index)
        # Initialize lists to hold bonds and angles
        bonds, angles = [], []

        # Loop through the polyphosphate length
        for i in range(n_atoms):
            atom1 = i
            atom2 = i + 1
            if atom2 < n_atoms:
                bonds.append([atom1, atom2, 0.27, 4000 * bonded_energy_scale])
            atom3 = atom2 + 1
            if atom3 < n_atoms:
                angles.append([atom1, atom2, atom3, 2.288, 80.0])

        # update dataframes
        bonds, angles = np.array(bonds), np.array(angles)
        self.polyphosphate_bonds = pd.DataFrame(bonds, columns=['a1', 'a2', 'r0', 'k_bond'])
        self.polyphosphate_angles = pd.DataFrame(angles, columns=['a1', 'a2', 'a3', 'theta0', 'k_angle'])
        # self.polyphosphate_angles.to_csv('test_anglesP.csv')
        # self.polyphosphate_bonds.to_csv('test_bondsP.csv')
        #update mass and charge
        for i in range(n_atoms):
            self.atoms.loc[i, 'mass'] = mass_dict['PO4']
            self.atoms.loc[i, 'charge'] = charge_dict['PO4']

class UpPipiRNAParser(object):
    """
    Mpipi RNA parser.
    """
    def __init__(self, cg_pdb, default_parse=True):
        """
        Initialize a single strand RNA with Mpipi model. 
        
        Parameters
        ----------
        cg_pdb : str
            CG RNA pdb file path. 
        
        default_parse : bool
            Whether to parse with default settings. 
        
        """
        self.pdb = cg_pdb
        self.traj = mdtraj.load(self.pdb)
        self.traj = helper_functions.make_cg_3beads_rna(self.traj)   
        self.atoms = helper_functions.parse_pdb(self.pdb)
        self.atoms = helper_functions.convert_pdb_to_3bead_RNA(self.atoms)
        # check if all the atoms are CG nucleotide atoms
        atom_names = self.atoms['name']
        assert (self.atoms['resname'].isin(_rna_beads).all() and atom_names.eq('RN').all())
        # assert (self.atoms['resname'].isin(_rna_nucleotides).all() and atom_names.isin(_rna_beads).all())
        if default_parse:
            # print('Parse molecule with default settings.')
            self.parse_mol()

    def parse_mol(self, frame=0, get_stacking_pairs=False, box=None, use_pbc=False, mass_dict=_upPipi_mass_dict,
                   charge_dict=_upPipi_charge_dict, bonded_energy_scale=2.0, non_bonded_energy_scale=1.0):
        """
        Parse molecule. 
        
        Parameters
        ----------
        exclude12 : bool
            Whether to exclude nonbonded interactions between 1-2 atom pairs. 
        
        mass_dict : dict
            Mass dictionary. 
        
        charge : float or int
            Nucleotide charge. 
        
        """
        atom_names = self.atoms
        bonds, angles, dihedrals_A, dihedrals_B = helper_functions.find_indices_3beads_rna(atom_names)
        self.rna_bonds = pd.DataFrame(bonds, columns=['a1', 'a2'])
        self.rna_bonds['r0'] = mdtraj.compute_distances(self.traj, bonds, periodic=use_pbc)[frame]
        self.rna_bonds.loc[:, 'k_bond'] = 20000*bonded_energy_scale 
        self.rna_angles = pd.DataFrame(angles, columns=['a1', 'a2', 'a3'])
        self.rna_angles['theta0'] = mdtraj.compute_angles(self.traj, angles, periodic=use_pbc)[frame]
        self.rna_angles.loc[:, 'k_angle'] =  83.68*bonded_energy_scale 
        self.rna_dihedrals = pd.DataFrame(columns=['a1', 'a2', 'a3', 'a4', 'periodicity', 'phi0', 'k_dihedral'])
        phi_A = mdtraj.compute_dihedrals(self.traj, dihedrals_A, periodic=use_pbc)[frame]
        phi_B = mdtraj.compute_dihedrals(self.traj, dihedrals_B, periodic=use_pbc)[frame]
        for i in range(dihedrals_A.shape[0]):
            kdi = 3.7656
            row = dihedrals_A[i].tolist() + [1, phi_A[i] + np.pi, kdi] 
            self.rna_dihedrals.loc[len(self.rna_dihedrals.index)] = row
            row = dihedrals_A[i].tolist() + [3, 3*(phi_A[i] + np.pi), (kdi/2)] 
            self.rna_dihedrals.loc[len(self.rna_dihedrals.index)] = row
        for i in range(dihedrals_B.shape[0]):
            kdi = 6.276
            row = dihedrals_B[i].tolist() + [1, phi_B[i] + np.pi, kdi] 
            self.rna_dihedrals.loc[len(self.rna_dihedrals.index)] = row
            row = dihedrals_B[i].tolist() + [3, 3*(phi_B[i] + np.pi), (kdi/2)] 
            self.rna_dihedrals.loc[len(self.rna_dihedrals.index)] = row
        if get_stacking_pairs:
            B_idxs = self.atoms[self.atoms['resname'].isin(_rna_nucleotides)].index
            stacking_pairs_list = [(B_idxs[i], B_idxs[i+1]) for i in range(len(B_idxs) - 1)]
            self.stacking_pairs = pd.DataFrame(stacking_pairs_list, columns=['a1', 'a2'])
            self.stacking_pairs.loc[:, 'epsilon'] = 0.9
            self.stacking_pairs.loc[:, 'mu'] = 0.36
        # self.parse_exclusions(exclude12, exclude13, exclude14) 
        for i, row in self.atoms.iterrows():
            self.atoms.loc[i, 'mass'] = mass_dict[row['resname']]
            self.atoms.loc[i, 'charge'] = charge_dict[row['resname']]
