import numpy as np
import pandas as pd
from itertools import product
try:
    import openmm.unit as unit
except ImportError:
    import simtk.unit as unit
from openCG.forcefields.cg_model import CGModel
from openCG.forcefields import functional_terms
from openCG.utils import helper_functions
from openCG.lib import _amino_acids, _rna_nucleotides, _rna_beads, _kcal_to_kj
import sys
import os

__location__ = os.path.dirname(os.path.abspath(__file__))

class doremiModel(CGModel):
    """
    The class for Mpipi protein and RNA models. 
    This class inherits CGModel class. 
    We follow the parameters provided in the Mpipi LAMMPS input file. 
    """
    def __init__(self):
        """
        Initialize. 
        
        """
        self.atoms = None
        self.bonded_attr_names = ['protein_bonds', 'rna_bonds', 'exclusions', 'protein_bonds', 'protein_angles', 'protein_dihedrals', 'native_pairs', 
                                  'rna_bonds', 'rna_angles', 'stacking_pairs', 'rna_dihedrals', 'protein_exclusions', 'rna_exclusions', 'repulsions']

    def parse_all_exclusions(self):
        """
        Parse all the exclusions (including protein exclusions and RNA exclusions). 
        Run this command before adding nonbonded interactions. 
        
        """
        if hasattr(self, 'protein_exclusions'):
            if getattr(self, 'protein_exclusions') is None:
                self.protein_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        else:
            self.protein_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        if hasattr(self, 'rna_exclusions'):
            if getattr(self, 'rna_exclusions') is None:
                self.rna_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        else:
            self.rna_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        exclusions = pd.concat([self.protein_exclusions, self.rna_exclusions], ignore_index=True)

        # df = self.atoms
        # CA_idxs = df[df['name'].isin(['CA'])].index
        # # CA_idxs = df[(df['name'] == 'CA') & (df['charge'] == 0)].index
        # bbRN_idxs = df[df['resname'].isin(['SUG', 'PHO'])].index
        # na_idxs = df[df['resname'].isin(_rna_nucleotides)].index
        # SUG_idxs = df[df['resname'].isin(['SUG'])].index
        # PHO_idxs = df[df['resname'].isin(['PHO'])].index

        # combinations = list(product(CA_idxs, bbRN_idxs))
        # combinations.extend(list(filter(lambda pair: abs(pair[0] - pair[1]) >= 5, product(bbRN_idxs, na_idxs)))) 
        # combinations.extend(list(filter(lambda pair: abs(pair[0] - pair[1]) >= 5, product(PHO_idxs, SUG_idxs)))) 
        # # combinations.extend(list(filter(lambda pair: abs(pair[0] - pair[1]) >= 5, product(SUG_idxs, SUG_idxs)))) 
        # CA_RN_exclusions = pd.DataFrame(combinations, columns=['a1', 'a2'])
        # exclusions = pd.concat([exclusions, CA_RN_exclusions], ignore_index=True)

        exclusions = exclusions.sort_values(by=['a1'], ignore_index=True)
        exclusions = exclusions.drop_duplicates(ignore_index=True)
        self.exclusions = exclusions.sort_values(by=['a1', 'a2'], ignore_index=True)

    def add_protein_bonds(self, force_group=1):
        """
        Add protein bonds. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        print('Add protein bonds.')
        force = functional_terms.harmonic_bond_term(self.protein_bonds, self.use_pbc, force_group)
        self.system.addForce(force)
    
    def add_rna_bonds(self, force_group=2):
        """
        Add RNA bonds. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        print('Add RNA bonds.')
        force = functional_terms.harmonic_bond_term(self.rna_bonds, self.use_pbc, force_group)
        self.system.addForce(force)
    
    # def add_contacts(self, cutoff_to_sigma_ratio=3, force_group=3):
    #     """
    #     Add nonbonded contacts, which is of Wang-Frenkel functional form. 
        
    #     Parameters
    #     ----------
        
    #     """
    #     print('Add nonbonded contacts.')
    #     atom_types = []
    #     for i, row in self.atoms.iterrows():
    #         if (row['resname'] in (_amino_acids + _rna_beads)) and (row['name'] in ['CA', 'RN']):
    #             atom_types.append((_amino_acids + _rna_beads).index(row['resname']))
    #         else:
    #             sys.exit('Error: atom type cannot recognize.')
    #     epsilon_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
    #     sigma_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
    #     mu_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
    #     nu_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
    #     # in df_Mpipi_parameters, RNA nucleotide names are RNA_A, RNA_C, RNA_G, RNA_U
    #     df_Mpipi_parameters = pd.read_csv(f'{__location__}/parameters/Mpipi_parameters.csv')  
    #     _ext_rna_nucleotides = [f'RNA_{x}' for x in _rna_beads]
    #     for i, row in df_Mpipi_parameters.iterrows():
    #         a1 = (_amino_acids + _ext_rna_nucleotides).index(row['atom_type1'])
    #         a2 = (_amino_acids + _ext_rna_nucleotides).index(row['atom_type2'])
    #         epsilon_wf_map[a1, a2] = float(row['epsilon'])
    #         epsilon_wf_map[a2, a1] = float(row['epsilon'])
    #         sigma_wf_map[a1, a2] = float(row['sigma'])
    #         sigma_wf_map[a2, a1] = float(row['sigma'])
    #         mu_wf_map[a1, a2] = float(row['mu'])
    #         mu_wf_map[a2, a1] = float(row['mu'])
    #         nu_wf_map[a1, a2] = float(row['nu'])
    #         nu_wf_map[a2, a1] = float(row['nu'])
    #     force = functional_terms.wang_frenkel_term(atom_types, self.exclusions, self.use_pbc, epsilon_wf_map, 
    #                                               sigma_wf_map, mu_wf_map, nu_wf_map, cutoff_to_sigma_ratio, 
    #                                               force_group)
    #     self.system.addForce(force)
   
    def add_contacts(self, hydropathy_scale='KR', epsilon=0.2*_kcal_to_kj, mu=1, delta=0.08, force_group=3):
        """
        Add nonbonded contacts. 
        
        The raw hydropathy scale is scaled and shifted by: mu*lambda - delta
        
        Parameters
        ----------
        hydropathy_scale : str
            Hydropathy scale, can be KR or Urry. 
        
        epsilon : float or int
            Contact strength. 
        
        mu : float or int
            Hydropathy scale factor. 
        
        delta : float or int
            Hydropathy shift factor. 
        
        force_group : int
            Force group. 
            
        """
        print('Add nonbonded contacts.')
        resname_list = self.atoms['resname'].tolist()
        atoms_template = _amino_acids+_rna_beads
        atom_types = [atoms_template.index(x) for x in resname_list]
        if hydropathy_scale == 'KR':
            print('Use KR hydropathy scale.')
            df_contact_parameters = pd.read_csv(f'/home_b/ilan/scripts/openCG/forcefields/parameters/HPS_KR_parameters.csv')
        else:
            sys.exit(f'Error: hydropathy scale {hydropathy_scale} cannot be recognized!')
        sigma_ah_map, lambda_ah_map = np.zeros((len(atoms_template), len(atoms_template))), np.zeros((len(atoms_template), len(atoms_template)))
        for i, row in df_contact_parameters.iterrows():
            atom_type1 = atoms_template.index(row['atom_type1'])
            atom_type2 = atoms_template.index(row['atom_type2'])
            sigma_ah_map[atom_type1, atom_type2] = row['sigma']
            sigma_ah_map[atom_type2, atom_type1] = row['sigma']
            lambda_ah_map[atom_type1, atom_type2] = row['lambda']
            lambda_ah_map[atom_type2, atom_type1] = row['lambda']
        print(f'Scale factor mu = {mu} and shift delta = {delta}.')
        lambda_ah_map = mu*lambda_ah_map - delta
        force = functional_terms.ashbaugh_hatch_term(atom_types, self.exclusions, self.use_pbc, epsilon, 
                                                    sigma_ah_map, lambda_ah_map, force_group)
        self.system.addForce(force)

    def add_dh_potential(self, salt_conc=0.1, dielectric_water=80.0, cutoff=3.5*unit.nanometer, force_group=4):
        """
        Add Debye-Huckel electrostatic interactions. 
        
        Parameters
        ----------
        conc : Quantity
            salt concentation in M. 
        
        dielectric_water : float or int
            Dielectric constant of water. 
        
        cutoff : Quantity
            Cutoff distance. 
        
        force_group : int
            Force group. 
        
        """
        print('Add Debye-Huckel electrostatic interactions.')
        print(f'Set Debye length as {1/ (10* (0.32 * np.sqrt(salt_conc)))} nm.')
        print(f'Set water dielectric as {dielectric_water}.')
        charges = self.atoms['charge'].tolist()
        force = functional_terms.DH_term(charges, self.exclusions, self.use_pbc, salt_conc, dielectric_water, cutoff, force_group)
        self.system.addForce(force)

    def add_protein_angles(self, force_group=5):
        """
        Add protein angles.
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'protein_angles'):
            print('Add protein angles.')
            force = functional_terms.harmonic_angle_term(self.protein_angles, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_protein_dihedrals(self, force_group=6):
        """
        Add protein dihedrals. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'protein_dihedrals'):
            print('Add protein dihedrals.')
            force = functional_terms.periodic_dihedral_term(self.protein_dihedrals, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_native_pairs(self, force_group=7):
        """
        Add native pairs. 
        
        Parameters
        ----------
        force_group : int
            Force group.
        
        """
        if hasattr(self, 'native_pairs'):
            print('Add native pairs.')
            force = functional_terms.native_pair_12_10_term(self.native_pairs, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_rna_angles(self, force_group=8):
        """
        Add protein angles.
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'rna_angles'):
            print('Add rna angles.')
            force = functional_terms.harmonic_angle_term(self.rna_angles, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_rna_dihedrals(self, force_group=9):
        """
        Add rna dihedrals. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'rna_dihedrals'):
            print('Add rna dihedrals.')
            force = functional_terms.periodic_dihedral_term(self.rna_dihedrals, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_stacking_pairs(self, force_group=10):
        """
        Add stacking pairs. 
        
        Parameters
        ----------
        force_group : int
            Force group.
        
        """
        if hasattr(self, 'stacking_pairs'):
            print('Add stacking pairs.')
            force = functional_terms.native_pair_12_10_term(self.stacking_pairs, self.use_pbc, force_group)
            self.system.addForce(force)

    def add_repulsions(self, epsilon=1, sigma=1, force_group=11):
        print('Add repulsions.')
        df = self.atoms
        # CA_idxs = df[df['name'].isin(['CA'])].
        CA_idxs = df[(df['name'] == 'CA') & (df['charge'] == 0)].index
        bbRN_idxs = df[df['resname'].isin(['SUG', 'PHO'])].index
        combinations = list(product(CA_idxs, bbRN_idxs))
        repulsions = pd.DataFrame(combinations, columns=['a1', 'a2'])
        repulsions = repulsions.sort_values(by=['a1'], ignore_index=True)
        repulsions = repulsions.drop_duplicates(ignore_index=True)
        self.repulsions = repulsions.sort_values(by=['a1', 'a2'], ignore_index=True)
        self.repulsions.loc[:, 'epsilon'] = epsilon
        self.repulsions.loc[:, 'sigma'] = sigma
        force = functional_terms.repulsions(self.repulsions, self.use_pbc, force_group)
        self.system.addForce(force)