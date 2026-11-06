from typing import Union
import numpy as np
import pandas as pd
from itertools import product, combinations
try:
    import openmm.unit as unit
except ImportError:
    import simtk.unit as unit
import sys

from openCG.forcefields.cg_model import CGModel
from openCG.forcefields import functional_terms
from openCG.utils import helper_functions
from openCG.lib import _amino_acids, _rna_nucleotides, _rna_beads, _kcal_to_kj, NA, kB, EC, VEP
import os

__location__ = os.path.dirname(os.path.abspath(__file__))

class UpPipiModel(CGModel):
    """
    The class for Mpipi protein and RNA models. 
    This class inherits CGModel class. 
    We follow the parameters provided in the Mpipi LAMMPS input file. 
    """
    def __init__(self, parser=None):
        """
        Initialize. 
        
        """
        if not parser is None:
            self.atoms = parser.atoms
            self.protein_bonds = parser.protein_bonds
            self.protein_angles = parser.protein_angles
            if hasattr(parser, 'protein_dihedrals'):
                self.protein_dihedrals = parser.protein_dihedrals
        self.bonded_attr_names = ['protein_bonds', 'rna_bonds', 'exclusions', 'protein_bonds', 'protein_angles', 'protein_dihedrals', 'native_pairs', 
                                    'rna_bonds', 'rna_angles', 'stacking_pairs', 'rna_dihedrals', 'protein_exclusions','polyphosphate_bonds','polyphosphate_angles', 'rna_exclusions', 
                                    'repulsions','protein_repulsions','polyP_exclusions','bonds','angles','dihedrals','stackings','pair_definition','cross_definition','particle_definition',
                                    'bias_dna','native_dna_bonds',"dna_repulsions","protein_dna_repulsions"]

    def parse_all_exclusions(self, exclusions_df: Union[pd.DataFrame, None] = None, dh_exclusion_df: Union[pd.DataFrame, None] = None, polyP_exc_df: Union[pd.DataFrame, None] = None):
        """
        Parse all the exclusions (including protein exclusions and RNA exclusions). 
        Run this command before adding nonbonded interactions. 
        
        """
        # if exclusions_df is None or dh_exclusion_df is None:
        #     if hasattr(self, 'protein_exclusions'):
        #         if getattr(self, 'protein_exclusions') is None:
        #             self.protein_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        #     else:
        #         self.protein_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        #     if hasattr(self, 'rna_exclusions'):
        #         if getattr(self, 'rna_exclusions') is None:
        #             self.rna_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        #     else:
        #         self.rna_exclusions = pd.DataFrame(columns=['a1', 'a2'])
        #     if hasattr(self, 'polyP_exclusions'):
        #         if getattr(self, 'polyP_exclusions') is None:
        #             self.polyP_exclusions = pd.DataFrame(columns=['a1', 'a2'])
            # exclusions = pd.concat([self.protein_exclusions, self.rna_exclusions], ignore_index=True)

            # exclusions = exclusions.sort_values(by=['a1'], ignore_index=True)
            # exclusions = exclusions.drop_duplicates(ignore_index=True)
            # self.exclusions = exclusions.sort_values(by=['a1', 'a2'], ignore_index=True)

        if exclusions_df is not None:
            self.protein_exclusions = pd.DataFrame(exclusions_df,columns=['a1', 'a2'])
            print('Exclusions for protein are provided. See test_exclusions.csv.')
        if polyP_exc_df is not None:
            self.polyP_exclusions = pd.DataFrame(polyP_exc_df,columns=['a1', 'a2'])
            print('PolyP exclusions are provided. See polyP_exclusions.csv.')
        if exclusions_df is not None and polyP_exc_df is not None:
            exclusions = pd.concat([self.protein_exclusions, self.polyP_exclusions], ignore_index=True)
        else:
            exclusions = self.protein_exclusions
        exclusions = exclusions.drop_duplicates(ignore_index=True)
        self.exclusions = exclusions.sort_values(by=['a1', 'a2'], ignore_index=True)
        self.exclusions.to_csv('test_exclusions.csv')
        self.dh_exclusions = exclusions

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
    
    def add_polyP_bonds(self, force_group=7):
        """
        Add polyP bonds. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        print('Add polyP bonds.')
        # print(self.polyphosphate_bonds)
        force = functional_terms.harmonic_bond_term(self.polyphosphate_bonds, self.use_pbc, force_group)
        self.system.addForce(force)

    def add_DNA_bonds(self, force_group=17):
        """
        Add DNA bonds following de Pablo's model. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        force = functional_terms.dna_bonds_term(self.bonds, self.use_pbc, force_group)
        print('added DNA bond force')
        self.system.addForce(force)

    def add_DNA_stackings(self, force_group=19):
        """
        Add DNA bonds following de Pablo's model. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        force = functional_terms.dna_stacking_term(self.stackings, self.use_pbc, force_group)
        print('add DNA stacking bond force')
        self.system.addForce(force)


    # def add_DNA_base_pairing(self, force_group=11):
    #     import openmm as mm
    #     import openmm.unit as unit
    #     _af = 1 * unit.degree / unit.radian  # angle scaling factor
    #     import itertools
    #     _dnaResidues = ['DA', 'DC', 'DT', 'DG']
    #     def basePairForce(self,force_group):
    #         pairForce = mm.CustomHbondForce('''energy;
    #                     energy=rep+1/2*(1+cos(dphi))*fdt1*fdt2*attr;
    #                     rep  = epsilon*(1-exp(-alpha*dr))^2*(1-step(dr));
    #                     attr = epsilon*(1-exp(-alpha*dr))^2*step(dr)-epsilon;
    #                     fdt1 = max(f1*pair0t1,pair1t1);
    #                     fdt2 = max(f2*pair0t2,pair1t2);
    #                     pair1t1 = step(pi/2+dt1)*step(pi/2-dt1);
    #                     pair1t2 = step(pi/2+dt2)*step(pi/2-dt2);
    #                     pair0t1 = step(pi+dt1)*step(pi-dt1);
    #                     pair0t2 = step(pi+dt2)*step(pi-dt2);
    #                     f1 = 1-cos(dt1)^2;
    #                     f2 = 1-cos(dt2)^2;
    #                     dphi = dihedral(d2,d1,a1,a2)-phi0;
    #                     dr    = distance(d1,a1)-sigma;
    #                     dt1   = rng*(angle(d2,d1,a1)-t01);
    #                     dt2   = rng*(angle(a2,a1,d1)-t02);''')
    #         if self.use_pbc:
    #             pairForce.setNonbondedMethod(pairForce.CutoffPeriodic)
    #         else:
    #             pairForce.setNonbondedMethod(pairForce.CutoffNonPeriodic)
    #         pairForce.setCutoffDistance(1.8)  # Paper
    #         pairForce.addPerDonorParameter('phi0')
    #         pairForce.addPerDonorParameter('sigma')
    #         pairForce.addPerDonorParameter('t01')
    #         pairForce.addPerDonorParameter('t02')
    #         pairForce.addPerDonorParameter('rng')
    #         pairForce.addPerDonorParameter('epsilon')
    #         pairForce.addPerDonorParameter('alpha')
    #         pairForce.addGlobalParameter('pi', np.pi)
    #         self.force = pairForce
    #         pairForce.setForceGroup(force_group)
    #         return pairForce

    #     basePairForces = {}
    #     pair_definition = self.pair_definition[self.pair_definition['DNA'] == self.DNAtype]
    #     for i, pair in pair_definition.iterrows():
    #         basePairForces.update({i: basePairForce(self,force_group=force_group)})
    #     self.forces = basePairForces

    #     pair_definition = self.pair_definition[self.pair_definition['DNA'] == self.DNAtype]
    #     atoms = self.atoms.copy()
    #     atoms['index'] = atoms.index
    #     atoms.index = zip(atoms['chainID'], atoms['resSeq'], atoms['name'])
    #     is_dna = atoms['resname'].isin(_dnaResidues)

    #     for i, pair in pair_definition.iterrows():
    #         D1 = atoms[(atoms['name'] == pair['Base1']) & is_dna].copy()
    #         A1 = atoms[(atoms['name'] == pair['Base2']) & is_dna].copy()

    #         try:
    #             D2 = atoms.loc[[(c, r, 'S') for c, r, n in D1.index]]
    #         except KeyError:
    #             for c, r, n in D1.index:
    #                 if (c, r, 'S') not in atoms.index:
    #                     print(f'Residue {c}:{r} does not have a Sugar atom (S)')
    #             raise KeyError

    #         try:
    #             A2 = atoms.loc[[(c, r, 'S') for c, r, n in A1.index]]
    #         except KeyError:
    #             for c, r, n in A1.index:
    #                 if (c, r, 'S') not in atoms.index:
    #                     print(f'Residue {c}:{r} does not have a Sugar atom (S)')
    #             raise KeyError

    #         D1_list = list(D1['index'])
    #         A1_list = list(A1['index'])
    #         D2_list = list(D2['index'])
    #         A2_list = list(A2['index'])

    #         # Define parameters
    #         parameters = [pair.torsion * _af,
    #                         pair.sigma,
    #                         pair.t1 * _af,
    #                         pair.t2 * _af,
    #                         pair.rang,
    #                         pair.epsilon,
    #                         pair.alpha]

    #         # Add donors and acceptors
    #         # Here I am including the same atom twice,
    #         # it doesn't seem to break things
    #         for d1, d2 in zip(D1_list, D2_list):
    #             self.forces[i].addDonor(d1, d2, -1, parameters)
    #             #print(d1, d2, d2, parameters)
    #         for a1, a2 in zip(A1_list, A2_list):
    #             self.forces[i].addAcceptor(a1, a2, -1)
    #             #print(a1, a2, a2)
    #         # Exclude interactions
    #         D1['donor_id'] = [i for i in range(len(D1))]
    #         A1['aceptor_id'] = [i for i in range(len(A1))]

    #         for (_i, atom_a), (_j, atom_b) in itertools.product(D1.iterrows(), A1.iterrows()):
    #             # Neighboring residues
    #             # The sequence exclusion was reduced to two residues
    #             # since the maximum number of exclusions in OpenCL is 4.
    #             # In the original 3SPN2 it was 3 residues (6 to 9)
    #             # This change has no noticeable effect
    #             if (atom_a.chainID == atom_b.chainID) and (abs(atom_a.resSeq - atom_b.resSeq) <= 2):
    #                 self.forces[i].addExclusion(atom_a['donor_id'], atom_b['aceptor_id'])
    #                 #print(_i, _j)
    
    #     for f in self.forces:
    #         self.system.addForce(self.forces[f])

    def add_DNA_base_pairing(self, force_group=21):
        """
        Add DNA base pairing (3SPN2) force using CustomHbondForce.
        One force per base pair definition. Includes exclusions for close-in-sequence residues (≤ 2 apart).
        """
        from openCG.forcefields.functional_terms.hbond_terms import dna_3spn2_base_pair_term

        # Initialize container for per-pair forces
        self.basePairForces = {}

        pair_df = self.pair_definition[self.pair_definition['DNA'] == self.DNAtype]

        atoms = self.atoms.copy()
        atoms['index'] = atoms.index
        atoms.index = list(zip(atoms['chainID'], atoms['resSeq'], atoms['name']))
        is_dna = atoms['resname'].isin(['DA', 'DT', 'DC', 'DG'])  # Replace with _dnaResidues if available

        _af = 1 * unit.degree / unit.radian
        exc_basepairing = pd.DataFrame(columns=['a1', 'a2'])

        for i, pair in pair_df.iterrows():
            # Create new CustomHbondForce per base pair
            force = dna_3spn2_base_pair_term(use_pbc=self.use_pbc, force_group=force_group)
            self.basePairForces[i] = force

            # Get donor and acceptor atoms and corresponding sugars
            D1 = atoms[(atoms['name'] == pair['Base1']) & is_dna].copy()
            A1 = atoms[(atoms['name'] == pair['Base2']) & is_dna].copy()

            try:
                D2 = atoms.loc[[(c, r, 'S') for c, r, _ in D1.index]]
                A2 = atoms.loc[[(c, r, 'S') for c, r, _ in A1.index]]
            except KeyError as e:
                for c, r, _ in D1.index:
                    if (c, r, 'S') not in atoms.index:
                        print(f'Residue {c}:{r} is missing sugar atom S')
                for c, r, _ in A1.index:
                    if (c, r, 'S') not in atoms.index:
                        print(f'Residue {c}:{r} is missing sugar atom S')
                raise e

            D1_list = list(D1['index'])
            D2_list = list(D2['index'])
            A1_list = list(A1['index'])
            A2_list = list(A2['index'])

            # Define 3SPN2 parameters per pair
            parameters = [
                pair.torsion * _af,
                pair.sigma,
                pair.t1 * _af,
                pair.t2 * _af,
                pair.rang,
                pair.epsilon,
                pair.alpha
            ]

            # Add donors and acceptors
            donor_ids = []
            acceptor_ids = []
            for d1, d2 in zip(D1_list, D2_list):
                donor_id = force.addDonor(d1, d2, -1, parameters)
                donor_ids.append(donor_id)
            for a1, a2 in zip(A1_list, A2_list):
                acceptor_id = force.addAcceptor(a1, a2, -1)
                acceptor_ids.append(acceptor_id)

            # Add sequence-based exclusions (resSeq distance ≤ 2)
            for idx_d, donor_idx in enumerate(D1_list):
                for idx_a, acceptor_idx in enumerate(A1_list):
                    donor_atom = atoms.iloc[donor_idx]
                    acceptor_atom = atoms.iloc[acceptor_idx]
                    if donor_atom['chainID'] == acceptor_atom['chainID']:
                        if abs(donor_atom['resSeq'] - acceptor_atom['resSeq']) <= 2:
                            force.addExclusion(donor_ids[idx_d], acceptor_ids[idx_a])
                            exc_basepairing = pd.concat([
                                exc_basepairing,
                                pd.DataFrame({'a1': [donor_ids[idx_d]], 'a2': [acceptor_ids[idx_a]]})
                            ], ignore_index=True)

            self.system.addForce(force)

        print("DNA base pairing with exclusions added.")
        return exc_basepairing



    def add_DNA_exclusion(self, force_group=13):
        from openCG.forcefields.functional_terms.hbond_terms import excForce
        _dnaResidues = ['DA', 'DT', 'DC', 'DG']
        if hasattr(self, 'particle_definition'):
            particle_definition = self.particle_definition[self.particle_definition['DNA'] == self.DNAtype]
            particle_definition.index = particle_definition.name

        self.excForce = excForce(self,force_group=force_group)
        # Reduces or increases the cutoff to the maximum particle radius
        if hasattr(self, "particle_definition"):
            self.excForce.setCutoffDistance(particle_definition.radius.max())
        else:
            self.excForce.setCutoffDistance(0.8)

        # Select only dna atoms
        is_dna = self.atoms['resname'].isin(_dnaResidues)
        atoms = self.atoms.copy()
        atoms['is_dna'] = is_dna
        for i, atom in atoms.iterrows():
            if atom.is_dna:
                param = particle_definition.loc[atom['name']]
                parameters = [param.epsilon,
                              param.radius]
            else:
                # print("[!] Non-DNA atom found in DNA exclusions:", atom['name'])
                parameters = [0, 0.4]  # Null energy and some radius)
                # parameters = [0.5, 0.57]
            # print(i, parameters)
            self.excForce.addParticle(parameters)

        exclusions_df = self.exclusions
        for _,exc_pair in exclusions_df.iterrows():
            self.excForce.addExclusion(exc_pair["a1"],exc_pair["a2"])
        print("Added DNA exclusions force")
        self.system.addForce(self.excForce)


    def add_DNA_cross_stacking(self, force_group=12, OpenCLPatch=True):
        from openCG.forcefields.functional_terms.hbond_terms import crossStackingForce
        _dnaResidues = ['DA', 'DT', 'DC', 'DG']
        _af = 1 * unit.degree / unit.radian
        _complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}

        crossStackingForces = {}
        for base in ['A', 'T', 'G', 'C']:
            crossStackingForces.update({base: (crossStackingForce(self, parametersOnDonor=False, force_group=force_group),
                                               crossStackingForce(self, parametersOnDonor=False, force_group=force_group))})
        self.crossStackingForces = crossStackingForces

        atoms = self.atoms.copy()
        atoms['index'] = atoms.index
        atoms.index = zip(atoms['chainID'], atoms['resSeq'], atoms['name'].replace(['A', 'C', 'T', 'G'], 'B'))
        is_dna = atoms['resname'].isin(_dnaResidues)
        bases = atoms[atoms['name'].isin(['A', 'T', 'G', 'C']) & is_dna]
        D1 = bases
        D2 = atoms.reindex([(c, r, 'S') for c, r, n in bases.index])
        D3 = atoms.reindex([(c, r + 1, 'B') for c, r, n in bases.index])
        A1 = D1
        A2 = D2
        A3 = atoms.reindex([(c, r - 1, 'B') for c, r, n in bases.index])

        D2.index = D1.index
        D3.index = D1.index
        temp = pd.concat([D1, D2, D3], axis=1, keys=['D1', 'D2', 'D3'])
        sel = temp[temp['D3', 'name'].isin(['A', 'T', 'G', 'C']) &
                   temp['D2', 'name'].isin(['S']) &
                   (temp['D3', 'chainID'] == temp['D1', 'chainID']) &
                   (temp['D2', 'chainID'] == temp['D1', 'chainID'])].index
        D1 = atoms.reindex(sel)
        D2 = atoms.reindex([(c, r, 'S') for c, r, n in sel])
        D3 = atoms.reindex([(c, r + 1, 'B') for c, r, n in sel])

        A2.index = A1.index
        A3.index = A1.index
        temp = pd.concat([A1, A2, A3], axis=1, keys=['A1', 'A2', 'A3'])
        sel = temp[temp['A3', 'name'].isin(['A', 'T', 'G', 'C']) &
                   temp['A2', 'name'].isin(['S']) &
                   (temp['A3', 'chainID'] == temp['A1', 'chainID']) &
                   (temp['A2', 'chainID'] == temp['A1', 'chainID'])].index
        A1 = atoms.reindex(sel)
        A2 = atoms.reindex([(c, r, 'S') for c, r, n in sel])
        A3 = atoms.reindex([(c, r - 1, 'B') for c, r, n in sel])

        cross_definition = self.cross_definition[self.cross_definition['DNA'] == self.DNAtype].copy()
        i = [a for a in zip(cross_definition['Base_d1'], cross_definition['Base_a1'], cross_definition['Base_a3'])]
        cross_definition.index = i

        donors = {i: [] for i in ['A', 'T', 'G', 'C']}
        for donator, donator2, d1, d2, d3 in zip(D1.itertuples(), D3.itertuples(), D1['index'], D2['index'], D3['index']):
            d1t = donator.name
            d3t = donator2.name
            c1, c2 = self.crossStackingForces[d1t]
            a1t = _complement[d1t]
            param = cross_definition.loc[[(a1t, d1t, d3t)]].squeeze()
            parameters = [param['t03'] * _af,
                          param['T0CS_2'] * _af,
                          param['rng_cs2'],
                          param['rng_bp'],
                          param['eps_cs2'],
                          param['alpha_cs2'],
                          param['Sigma_2']]
            c1.addDonor(d1, d2, d3)
            c2.addAcceptor(d1, d2, d3,parameters)
            donors[d1t] += [d1]

        aceptors = {i: [] for i in ['A', 'T', 'G', 'C']}
        for aceptor, aceptor2, a1, a2, a3 in zip(A1.itertuples(), A3.itertuples(), A1['index'], A2['index'], A3['index']):
            a1t = aceptor.name
            a3t = aceptor2.name
            c1, c2 = self.crossStackingForces[_complement[a1t]]
            d1t = _complement[a1t]
            param = cross_definition.loc[[(d1t, a1t, a3t)]].squeeze()
            parameters = [param['t03'] * _af,
                          param['T0CS_1'] * _af,
                          param['rng_cs1'],
                          param['rng_bp'],
                          param['eps_cs1'],
                          param['alpha_cs1'],
                          param['Sigma_1']]

            c1.addAcceptor(a1, a2, a3, parameters)
            c2.addDonor(a1, a2, a3)
            aceptors[_complement[a1t]] += [a1]

        for base in ['A', 'T', 'G', 'C']:
            c1, c2 = self.crossStackingForces[base]
            for ii, i in enumerate(donors[base]):
                for jj, j in enumerate(aceptors[base]):
                    maxn = 6 if OpenCLPatch else 9
                    if (self.atoms.at[i, 'chainID'] == self.atoms.at[j, 'chainID'] and abs(i - j) <= maxn) or \
                            (not OpenCLPatch and i > j):
                        # try:
                        #     self.crossStackingForces[base][0].getDonorParameters(ii)
                        
                        c1.addExclusion(ii, jj)
                        c2.addExclusion(jj, ii)
        # for base in ['A', 'T', 'G', 'C']:
        #     c1, c2 = self.crossStackingForces[base]
        #     num_donors = c1.getNumDonors()
        #     num_acceptors = c2.getNumAcceptors()

        #     for ii, i in enumerate(donors[base]):
        #         for jj, j in enumerate(aceptors[base]):
        #             if ii >= num_donors or jj >= num_acceptors:
        #                 continue  # skip invalid index

        #             maxn = 6 if OpenCLPatch else 9
        #             try:
        #                 if (self.atoms.at[i, 'chainID'] == self.atoms.at[j, 'chainID'] and abs(i - j) <= maxn) or \
        #                 (not OpenCLPatch and i > j):
        #                     c1.addExclusion(ii, jj)
        #                     c2.addExclusion(jj, ii)
        #             except Exception as e:
        #                 print(f"[WARNING] Skipping exclusion ({ii}, {jj}): {e}")

        for c1, c2 in self.crossStackingForces.values():
            self.system.addForce(c1)
            self.system.addForce(c2)
        
        # print(c1.getEnergyFunction())
        # print(c2.getEnergyFunction())
        #prrint donors

        print(f"DNA cross-stacking with exclusions added.")

    # def add_DNA_cross_stacking(self, force_group=22):
    #     """
    #     Add DNA cross-stacking forces following De Pablo's 3SPN2 logic.
    #     One donor/acceptor CustomHbondForce pair per base (A, T, G, C).
    #     Uses parameters from `cross_definition` and atom triplets from `self.stackings`.

    #     Returns:
    #     -------
    #     pd.DataFrame of applied donor-acceptor exclusions for short sequence neighbors.
    #     """
    #     from openCG.forcefields.functional_terms.hbond_terms import crossStackingForce
    #     _af = 1 * unit.degree / unit.radian
    #     bases = ['A', 'T', 'G', 'C']
    #     max_res_gap = 6

    #     # 1. Initialize per-base donor/acceptor force pairs
    #     self.crossStackingForces = {}
    #     for base in bases:
    #         donor_force = crossStackingForce(parametersOnDonor=True)
    #         acceptor_force = crossStackingForce(parametersOnDonor=False)
    #         donor_force.setForceGroup(force_group)
    #         acceptor_force.setForceGroup(force_group)
    #         self.crossStackingForces[base] = (donor_force, acceptor_force)

    #     # 2. Load atoms and cross-stacking parameter definitions
    #     atoms = self.atoms.copy()
    #     atoms['index'] = atoms.index
    #     cross_def = self.cross_definition[self.cross_definition['DNA'] == self.DNAtype].copy()
    #     cross_def.index = list(zip(cross_def['Base_d1'], cross_def['Base_a1'], cross_def['Base_a3']))
    #     print("Available stacking parameter keys in cross_def:")
    #     for k in cross_def.index[:10]:
    #         print(f"  {k}")
    #     print(f"Total available keys: {len(cross_def)}")

    #     donors_by_base = {b: [] for b in bases}
    #     acceptors_by_base = {b: [] for b in bases}

    #     print(f"Total stacking entries: {len(self.stackings)}")

    #     for _, row in self.stackings.iterrows():
    #         # Find acceptor atoms by name on the same residue as donor aai
    #         try:
    #             a1 = atoms.loc[(atoms.at[int(row['aai']), 'chainID'],
    #                             atoms.at[int(row['aai']), 'resSeq'],
    #                             row['i']), 'index']
    #             a2 = atoms.loc[(atoms.at[int(row['aai']), 'chainID'],
    #                             atoms.at[int(row['aai']), 'resSeq'],
    #                             row['j']), 'index']
    #             a3 = atoms.loc[(atoms.at[int(row['aai']), 'chainID'],
    #                             atoms.at[int(row['aai']), 'resSeq'] - 1,
    #                             row['k']), 'index']
    #         except KeyError as e:
    #             print(f"[!] Acceptor lookup failed for names ({row['i']}, {row['j']}, {row['k']})")
    #             continue

    #         print(f"[✓] Matched row: Donor=({row['aai']},{row['aaj']},{row['aak']}), Acceptor=({a1},{a2},{a3})")


    #         try:
    #             base_d1 = atoms.at[d1, 'resname'][-1]  # get last char: 'DA' -> 'A'
    #             base_a1 = atoms.at[a1, 'resname'][-1]
    #             base_a3 = atoms.at[a3, 'resname'][-1]

    #         except KeyError:
    #             continue

    #         key = (base_d1, base_a1, base_a3)
    #         print(f"Key: {key}")
    #         if key in cross_def.index:
    #             print(f"[✓] Matched key: {key}")
    #         else:
    #             print(f"[✗] Not matched: {key} vs index")
    #             print("  Type:", type(key[0]), type(list(cross_def.index)[0][0]))
    #             print("  In index:", key in cross_def.index)

    #         if key not in cross_def.index:
    #             print(f"[SKIP] Missing key in cross_def: {key}")
    #             continue
    #         print(f"[✓] Adding donor {d1, d2, d3} and acceptor {a1, a2, a3} for key {key}")


    #         param = cross_def.loc[key]

    #         # Per-site parameters (match donor/acceptor target in 3SPN2)
    #         donor_params = [
    #             param['T0CS_2'] * _af,
    #             param['rng_cs2'],
    #             param['eps_cs2'],
    #             param['alpha_cs2'],
    #             param['Sigma_2'],
    #         ]
    #         acceptor_params = [
    #             param['t03'] * _af,
    #             param['T0CS_1'] * _af,
    #             param['rng_cs1'],
    #             param['rng_bp'],
    #             param['eps_cs1'],
    #             param['alpha_cs1'],
    #             param['Sigma_1'],
    #         ]

    #         # Add to force objects if base identity matches
    #         if base_d1 in self.crossStackingForces and base_a1 in self.crossStackingForces:
    #             donor_force, _ = self.crossStackingForces[base_d1]
    #             _, acceptor_force = self.crossStackingForces[base_a1]

    #             donor_id = donor_force.addDonor(d1, d2, d3, donor_params)
    #             acceptor_id = acceptor_force.addAcceptor(a1, a2, a3, acceptor_params)

    #             donors_by_base[base_d1].append((donor_id, d1))
    #             acceptors_by_base[base_a1].append((acceptor_id, a1))

    #     # 3. Apply exclusions for close-in-sequence pairs
    #     exc_cross_stacking = pd.DataFrame(columns=['a1', 'a2'])
    #     for base in bases:
    #         donor_force, acceptor_force = self.crossStackingForces[base]
    #         for di, d_idx in donors_by_base[base]:
    #             for ai, a_idx in acceptors_by_base[base]:
    #                 try:
    #                     d_chain = atoms.at[d_idx, 'chainID']
    #                     a_chain = atoms.at[a_idx, 'chainID']
    #                     d_res = atoms.at[d_idx, 'resSeq']
    #                     a_res = atoms.at[a_idx, 'resSeq']
    #                 except KeyError:
    #                     continue

    #                 if d_chain == a_chain and abs(d_res - a_res) <= max_res_gap:
    #                     donor_force.addExclusion(di, ai)
    #                     acceptor_force.addExclusion(ai, di)
    #                     exc_cross_stacking = pd.concat([
    #                         exc_cross_stacking,
    #                         pd.DataFrame({'a1': [di], 'a2': [ai]})
    #                     ], ignore_index=True)

    #     # 4. Add all force objects to system
    #     for donor_force, acceptor_force in self.crossStackingForces.values():
    #         self.system.addForce(donor_force)
    #         self.system.addForce(acceptor_force)

    #     print("DNA cross-stacking with exclusions added.")
    #     return exc_cross_stacking

    # def add_DNA_cross_stacking(self, force_group=22):
    #     """
    #     Mimics de Pablo's cross-stacking implementation:
    #     - Initializes base-specific CustomHbondForce pairs (donor, acceptor)
    #     - Adds donors and acceptors by base identity
    #     - Looks up parameters from cross_definition
    #     - Adds exclusions for short-range donor-acceptor pairs
    #     """
    #     from openCG.forcefields.functional_terms.hbond_terms import crossStackingForce
    #     _af = 1 * unit.degree / unit.radian
    #     bases = ['A', 'T', 'G', 'C']
    #     max_res_gap = 2

    #     # 1. Create per-base donor/acceptor forces
    #     self.crossStackingForces = {}
    #     for base in bases:
    #         donor_force = crossStackingForce(parametersOnDonor=True)
    #         acceptor_force = crossStackingForce(parametersOnDonor=False)
    #         donor_force.setForceGroup(force_group)
    #         acceptor_force.setForceGroup(force_group)
    #         self.crossStackingForces[base] = (donor_force, acceptor_force)

    #     # 2. Load atoms and stacking parameter definitions
    #     atoms = self.atoms.copy()
    #     atoms['index'] = atoms.index
    #     cross_def = self.cross_definition[self.cross_definition['DNA'] == self.DNAtype].copy()
    #     cross_def.index = list(zip(cross_def['Base_d1'], cross_def['Base_a1'], cross_def['Base_a3']))

    #     donors_by_base = {b: [] for b in bases}
    #     acceptors_by_base = {b: [] for b in bases}

    #     for _, row in self.stackings.iterrows():
    #         try:
    #             d1, d2, d3 = int(row['aai']), int(row['aaj']), int(row['aak'])
    #             a1, a2, a3 = int(row['i']), int(row['j']), int(row['k'])
    #         except ValueError:
    #             continue

    #         try:
    #             base_d1 = atoms.iloc[d1]['name']
    #             base_a1 = atoms.iloc[a1]['name']
    #             base_a3 = atoms.iloc[a3]['name']
    #         except (IndexError, KeyError):
    #             continue

    #         key = (base_d1, base_a1, base_a3)
    #         if key not in cross_def.index:
    #             continue

    #         param = cross_def.loc[key]

    #         # Parameters
    #         donor_params = [
    #             param['T0CS_2'] * _af,
    #             param['rng_cs2'],
    #             param['eps_cs2'],
    #             param['alpha_cs2'],
    #             param['Sigma_2'],
    #         ]
    #         acceptor_params = [
    #             param['t03'] * _af,
    #             param['T0CS_1'] * _af,
    #             param['rng_cs1'],
    #             param['rng_bp'],
    #             param['eps_cs1'],
    #             param['alpha_cs1'],
    #             param['Sigma_1'],
    #         ]

    #         # Choose donor and acceptor forces by base
    #         if base_d1 in self.crossStackingForces and base_a1 in self.crossStackingForces:
    #             donor_force, _ = self.crossStackingForces[base_d1]
    #             _, acceptor_force = self.crossStackingForces[base_a1]

    #             donor_id = donor_force.addDonor(d1, d2, d3, donor_params)
    #             acceptor_id = acceptor_force.addAcceptor(a1, a2, a3, acceptor_params)

    #             donors_by_base[base_d1].append((donor_id, d1))
    #             acceptors_by_base[base_a1].append((acceptor_id, a1))

        
    #     # 3. Add exclusions based on residue distance
    #     exc_cross_stacking = pd.DataFrame(columns=['a1', 'a2'])
    #     for base in bases:
    #         donor_force, acceptor_force = self.crossStackingForces[base]
    #         for di, d_idx in donors_by_base[base]:
    #             for ai, a_idx in acceptors_by_base[base]:
    #                 try:
    #                     d_chain = atoms.at[d_idx, 'chainID']
    #                     a_chain = atoms.at[a_idx, 'chainID']
    #                     d_res = atoms.at[d_idx, 'resSeq']
    #                     a_res = atoms.at[a_idx, 'resSeq']
    #                 except KeyError:
    #                     continue

    #                 if d_chain == a_chain and abs(d_res - a_res) <= max_res_gap:
    #                     # Add exclusions for close-in-sequence pairs
    #                     exc_cross_stacking = pd.concat([exc_cross_stacking, pd.DataFrame({'a1': [di], 'a2': [ai]})], ignore_index=True)
    #                     donor_force.addExclusion(di, ai)
    #                     acceptor_force.addExclusion(ai, di)

    #     # 4. Add all forces to the system
    #     for donor_force, acceptor_force in self.crossStackingForces.values():
    #         self.system.addForce(donor_force)
    #         self.system.addForce(acceptor_force)

    #     print("DNA cross-stacking with exclusions added.")
    #     return exc_cross_stacking
    

    def addNonBondedExclusions(dna, OpenCLPatch=True):
        import itertools
        _dnaResidues = ['DA', 'DT', 'DC', 'DG']
        _complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        is_dna = dna.atoms['resname'].isin(_dnaResidues)
        atoms = dna.atoms.copy()
        selection = atoms[is_dna].sort_index()
        selection['index'] = selection.index
        selection['neighbor'] = selection['chainID'].astype(str) + '_' + (selection['resSeq'] - 1).astype(str)
        selection.index = selection['chainID'].astype(str) + '_' + (selection['resSeq']).astype(str)

        exclusions = []
        for i, neighbor_res, self_res in zip(selection['index'], selection['neighbor'], selection.index):
            # Add exclusions for the same residue
            for j in selection.loc[self_res, 'index']:
                if i > j:
                    exclusions += [(j, i)]
            # Add exclusions with the neighboring residue on the same chain
            try:
                for j in selection.loc[neighbor_res, 'index']:
                    exclusions += [(j, i)]
            except KeyError:
                continue

        exclusions_bp = []
        if OpenCLPatch:
            # Add basepair exclusions
            for key in _complement:
                selection_N = atoms[is_dna & (atoms['name'] == key)]
                selection_C = atoms[is_dna & (atoms['name'] == _complement[key])]
                for i, j in itertools.product(selection_N.index, selection_C.index):
                    if i > j:
                        exclusions_bp += [(j, i)]

        exclusions = list(set(exclusions+exclusions_bp))
        # convert exclusions to df and return them
        exclusions_df = pd.DataFrame(exclusions, columns=['a1', 'a2'])
        exclusions_df = exclusions_df.sort_values(by=['a1', 'a2'], ignore_index=True)
        exclusions_df = exclusions_df.drop_duplicates(ignore_index=True)
        # exclusions_df.to_csv("/home_d/rivka/DNAopenmm/projects/MYCMAX/IDPH_DNA_exc.csv")
        return exclusions_df
        # for i, j in exclusions:
        #     force.addExclusion(i, j)

    def add_DNA_electrostatics_and_exclusions(self, force_group_excl=12, force_group_elec=13, 
                                            temperature=300*unit.kelvin, salt_concentration=100*unit.millimolar):
        """
        Add DNA nonbonded repulsion and Debye-Hückel electrostatics with exclusions.
        """
        from openCG.forcefields.functional_terms.hbond_terms import Exclusion, Electrostatics

        print("Adding DNA excluded volume force...")
        excl_force = Exclusion(self, force_group=force_group_excl, OpenCLPatch=True)
        excl_force.reset()
        excl_force.defineInteraction()
        self.system.addForce(excl_force.force)

        # print("Adding DNA electrostatics...")
        # elec_force = Electrostatics(self, force_group=force_group_elec, 
        #                             temperature=temperature, 
        #                             salt_concentration=salt_concentration,
        #                             OpenCLPatch=True)
        # elec_force.reset()
        # elec_force.defineInteraction()
        # self.system.addForce(elec_force.force)

        # print("DNA electrostatics and exclusions added.")


    # def add_DNA_pair_definition(self, force_group=21):
    #     """
    #     Add DNA pair defenitions bonds following de Pablo's model. 
        
    #     Parameters
    #     ----------
    #     force_group : int
    #         Force group. 
        
    #     """
    #     force = functional_terms.dna_3spn2_base_pair_term(self,self.use_pbc,cutoff=1.8,force_group=21)
    #     print('add DNA pair defenition H-bonds')
    #     self.system.addForce(force)
    #     print("Add dna basePair exlusions")
    #     force = functional_terms.dna_3spn2_base_pair_termExc(self,self.use_pbc,force_group=22)
    #     self.system.addForce(force)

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
    
    def add_contacts(self, cutoff_to_sigma_ratio=3, gamma=1.0, force_group=3, cationpi_factor=1.0):
        """
        Add nonbonded contacts, which is of Wang-Frenkel functional form. 
        
        Parameters
        ----------
        
        """

        dna_to_rna_resname = {'DA': 'A', 'DT': 'U', 'DG': 'G', 'DC': 'C'}
        rename_dict = {'S': 'SUG', 'P': 'PHO', 'T': 'U'}

        atom_types = []

        for i, row in self.atoms.iterrows():
            resname = row['resname']
            name = row['name']

            # Convert DNA residue names to RNA
            if resname in dna_to_rna_resname:
                resname = dna_to_rna_resname[resname]

            # Convert atom names
            name = rename_dict.get(name, name)

            # Check if this atom should be included
            if (resname in (_amino_acids + _rna_beads)): # and (name in ['CA', 'RN', 'A', 'U', 'C', 'G']):
                atom_types.append((_amino_acids + _rna_beads).index(resname))
            else:
                print(f"Unrecognized atom: resname={resname}")
                sys.exit("Error: atom type cannot recognize.")

        # for i, row in self.atoms.iterrows():
        #     if (row['resname'] in (_amino_acids + _rna_beads)) and (row['name'] in ['CA', 'RN']):
        #         atom_types.append((_amino_acids + _rna_beads).index(row['resname']))
        #     else:
        #         sys.exit('Error: atom type cannot recognize.')
        epsilon_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
        sigma_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
        mu_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
        nu_wf_map = np.zeros((len(_amino_acids + _rna_beads), len(_amino_acids + _rna_beads)))
        # in df_Mpipi_parameters, RNA nucleotide names are RNA_A, RNA_C, RNA_G, RNA_U
        df_Mpipi_parameters = pd.read_csv(f'{__location__}/parameters/Mpipi_parameters.csv')  
        _ext_rna_nucleotides = [f'RNA_{x}' for x in _rna_beads]
        for i, row in df_Mpipi_parameters.iterrows():
            a1 = (_amino_acids + _ext_rna_nucleotides).index(row['atom_type1'])
            a2 = (_amino_acids + _ext_rna_nucleotides).index(row['atom_type2'])
            epsilon_wf_map[a1, a2] = float(row['epsilon'])
            epsilon_wf_map[a2, a1] = float(row['epsilon'])
            if (row['atom_type1'] in ["ARO","GLS","PHD","GLD"] or (row['atom_type2'] in ["ARO","GLS","PHD","GLD"] )):
            # if (row['atom_type1'] in ["HIP","ARG","LYS"] and row['atom_type2'] in ["HIE","PHE","TYR", "TRP"]) or (row['atom_type2'] in ["HIP","ARG","LYS"] and row['atom_type1'] in ["HIE","PHE","TYR", "TRP"]):
                epsilon_wf_map[a1, a2]=epsilon_wf_map[a1, a2]*cationpi_factor
                epsilon_wf_map[a2, a1]=epsilon_wf_map[a2, a1]*cationpi_factor
                # print(row['atom_type1'],row['atom_type2'])
            sigma_wf_map[a1, a2] = float(row['sigma'])
            sigma_wf_map[a2, a1] = float(row['sigma'])
            mu_wf_map[a1, a2] = float(row['mu'])
            mu_wf_map[a2, a1] = float(row['mu'])
            nu_wf_map[a1, a2] = float(row['nu'])
            nu_wf_map[a2, a1] = float(row['nu'])
        # print(self.exclusions)
        force = functional_terms.wang_frenkel_term(atom_types, self.exclusions, self.use_pbc, gamma*epsilon_wf_map, 
                                                  sigma_wf_map, mu_wf_map, nu_wf_map, cutoff_to_sigma_ratio, 
                                                  force_group)
        print('Add nonbonded contacts in Wang-Frenkel functional form.')
        self.system.addForce(force)

    def add_HPS_contacts(self, epsilon=0.2*_kcal_to_kj, mu=1, delta=0.08, force_group=3):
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
        # print('Add nonbonded contacts.')
        resname_list = self.atoms['resname'].tolist()
        atoms_template = _amino_acids+_rna_beads
        atom_types = [atoms_template.index(x) for x in resname_list]
        # print('Use KR hydropathy scale.')
        df_contact_parameters = pd.read_csv(f'{__location__}/parameters/HPS_KR_parameters.csv')
        sigma_ah_map, lambda_ah_map = np.zeros((len(atoms_template), len(atoms_template))), np.zeros((len(atoms_template), len(atoms_template)))
        for i, row in df_contact_parameters.iterrows():
            atom_type1 = _amino_acids.index(row['atom_type1'])
            atom_type2 = _amino_acids.index(row['atom_type2'])
            sigma_ah_map[atom_type1, atom_type2] = row['sigma']
            sigma_ah_map[atom_type2, atom_type1] = row['sigma']
            lambda_ah_map[atom_type1, atom_type2] = row['lambda']
            lambda_ah_map[atom_type2, atom_type1] = row['lambda']
        print(f'Scale factor mu = {mu} and shift delta = {delta}.')
        lambda_ah_map = mu*lambda_ah_map - delta
        force = functional_terms.ashbaugh_hatch_term(atom_types, self.exclusions, self.use_pbc, epsilon, 
                                                    sigma_ah_map, lambda_ah_map, force_group)
        self.system.addForce(force)

    def add_dh_potential(self, salt_conc=0.1, dielectric_water=80.0, temp=300, cutoff=3.5*unit.nanometer, ar=0.14, force_group=4):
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
        print(f'Set water dielectric as {dielectric_water}.')
        charges = self.atoms['charge'].tolist()
        # print('charges')
        # print(charges)
        # print(self.exclusions)
        force = functional_terms.dh_elec_term(charges, self.exclusions, self.use_pbc, salt_conc, dielectric_water, temp , cutoff, ar, force_group)
        self.system.addForce(force)

    def add_DNA_angles(self, force_group=5):
        """
        Add DNA angles.
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        force = functional_terms.dna_angle_term(self.angles, self.use_pbc, force_group)
        self.system.addForce(force)
        print('Add DNA angles.')

    def add_polyP_angles(self, force_group=8):
        """
        Add polyP angles.
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'polyphosphate_angles'):
            # print('Add protein angles.')
            # print(self.polyphosphate_angles)
            force = functional_terms.harmonic_angle_term(self.polyphosphate_angles, self.use_pbc, force_group)
            self.system.addForce(force)
            print('Add polyP angles.')


    def add_protein_angles(self, force_group=5):
        """
        Add protein angles.
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'protein_angles'):
            # print('Add protein angles.')
            force = functional_terms.harmonic_angle_term(self.protein_angles, self.use_pbc, force_group)
            self.system.addForce(force)
            print('Add protein angles.')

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

    def add_DNA_dihedrals(self, force_group=16):
        """
        Add DNA dihedrals. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'dihedrals'):
            print('Add DNA dihedrals.')
            force = functional_terms.dna_3spn2_dihedral_term(self.dihedrals, self.use_pbc, force_group)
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

    def add_native_dna_bonds(self, force_group=14):
        """
        Add native DNA bonds. 
        
        Parameters
        ----------
        force_group : int
            Force group. 
        
        """
        if hasattr(self, 'native_dna_bonds'):
            print('Add native DNA bonds.')
            force = functional_terms.native_pair_12_10_term(self.native_dna_bonds, self.use_pbc, force_group)
            self.system.addForce(force)
    
    def add_dna_bias(self, force_group=13):
        """
        add a lennard-jones force to force first atom in protein tail to the center of DNA proximate 
        anchoring! To study effect of tail on DNA oly excluding tail=protein complex attraction
        """

        if hasattr(self,'bias_dna'):
            print('Added anchor of first atom to DNA center phosphate')
            force = functional_terms.native_pair_12_10_bias_term(self.bias_dna, self.use_pbc, force_group)
            print(self.bias_dna)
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
            print('Add RNA angles.')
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

    def add_repulsions(self, cutoff=0.8*unit.nanometer, force_group=11):
        
        if hasattr(self, 'protein_repulsions'):
            print('Add repulsions.')
            force = functional_terms.repulsions(self.protein_repulsions, self.use_pbc, cutoff, force_group)
            # exclusions_df = self.exclusions
            # for _,exc_pair in exclusions_df.iterrows():
            #     self.excForce.addExclusion(exc_pair["a1"],exc_pair["a2"])
            self.system.addForce(force)

    def add_dna_repulsions(self, cutoff=0.8*unit.nanometer, force_group=11):
        
        if hasattr(self, 'dna_repulsions'):
            print('Add repulsions.')
            force = functional_terms.repulsions(self.dna_repulsions, self.use_pbc, cutoff, force_group)
            self.system.addForce(force)

    def add_protein_dna_repulsions(self, cutoff=0.8*unit.nanometer, force_group=11):
        if hasattr(self, 'protein_dna_repulsions'):
            print('Add protein-DNA repulsions.')
            force = functional_terms.repulsions(self.protein_dna_repulsions, self.use_pbc, cutoff, force_group)
            # save to csv
            self.protein_dna_repulsions.to_csv('protein_dna_repulsions.csv', index=False)
            
            self.system.addForce(force)

    # def add_repulsions(self, epsilon=1, sigma=0.36, cutoff=0.8*unit.nanometer, force_group=11):
    #     # print('Add repulsions.')
    #     df = self.atoms
    #     CA_idxs = df[df['name'] == 'CA'].index
    #     bbRN_idxs = df[df['resname'].isin(['SUG', 'PHO'])].index
    #     RN_idxs = df[df['resname'].isin(['SUG', 'PHO']+_rna_nucleotides)].index
    #     PHO_idxs = df[df['resname'].isin(['PHO'])].index
    #     B_idxs = df[df['resname'].isin(_rna_nucleotides)].index

    #     CA_RN = list(product(CA_idxs, bbRN_idxs))
    #     CA_repulsions = pd.DataFrame(CA_RN, columns=['a1', 'a2'])

    #     RN_RN = list(combinations(RN_idxs, 2))
    #     RN_RN_repulsions = pd.DataFrame(RN_RN, columns=['a1', 'a2'])
    #     RN_RN_repulsions = RN_RN_repulsions[RN_RN_repulsions['a2'] >= RN_RN_repulsions['a1'] + 10]
    #     PHO_PHO = list(combinations(PHO_idxs, 2))
    #     PHO_PHO = pd.DataFrame(PHO_PHO, columns=['a1', 'a2'])
    #     RN_repulsions = RN_RN_repulsions.merge(PHO_PHO, on=['a1', 'a2'], how='outer', indicator=True).query('_merge == "left_only"').drop('_merge', axis=1)
    #     B_B = list(combinations(B_idxs, 2))
    #     B_B = pd.DataFrame(B_B, columns=['a1', 'a2'])
    #     RN_repulsions = RN_repulsions.merge(B_B, on=['a1', 'a2'], how='outer', indicator=True).query('_merge == "left_only"').drop('_merge', axis=1)
        
    #     repulsions = pd.concat([CA_repulsions, RN_repulsions]).reset_index(drop=True)
    #     self.repulsions = repulsions
    #     self.repulsions.loc[:, 'epsilon'] = epsilon
    #     self.repulsions.loc[:, 'sigma'] = sigma
    #     force = functional_terms.repulsions(self.repulsions, self.use_pbc, cutoff, force_group)
    #     self.system.addForce(force)

    def add_intermolecular_pairs(self, pairs, exclusions,force_group=12):
        """
        Add intermolecular pairs between monomers. 
        
        Parameters
        ----------
        force_group : int
            Force group.
        
        """
        self.intermolecular_pairs = pairs
        self.exclusions = pd.concat([self.protein_exclusions, exclusions]).reset_index(drop=True)

        if hasattr(self, 'intermolecular_pairs'):
            # print('Add intermolecular pairs.')
            force = functional_terms.native_pair_12_10_term(self.intermolecular_pairs, self.use_pbc, force_group)
            # force = functional_terms.native_pair_gaussian_term(self.intermolecular_pairs, self.use_pbc, force_group)
            self.system.addForce(force)

    # def save_bonds(self, file_name='bonds.csv'):
    #     """
    #     Save bonds as a dataframe.
    #     The order between protein-RNA should always correspond to TOP file.
    #     """
    #     bonds_list = []
        
    #     if hasattr(self, 'protein_bonds'):
    #         bonds_list.append(self.protein_bonds)
    #     if hasattr(self, 'rna_bonds'):
    #         bonds_list.append(self.rna_bonds)
    #     if hasattr(self, 'polyphosphate_bonds'):
    #         bonds_list.append(self.polyphosphate_bonds)
    #     if hasattr(self, 'bonds'):
    #         # extract bonded atoms from self.bonds
    #         bonds_dna = self.bonds
    #         bonds_dna = pd.DataFrame(bonds_dna, columns=['a1', 'a2'])

    #         bonds_list.append(self.bonds)
    #     # print(bonds_list)
    #     if bonds_list:
    #         pd.concat(bonds_list).reset_index(drop=True).to_csv(file_name)
    def save_bonds(self, file_name='bonds.csv'):
        """
        Save bonds as a unified dataframe with consistent format:
        a1, a2, r0, k_bond

        - Combines protein, RNA, polyP, and DNA bonds
        - DNA bonds are converted to the common format
        """
        bonds_list = []

        # Protein bonds
        if hasattr(self, 'protein_bonds'):
            bonds_list.append(self.protein_bonds[['a1', 'a2', 'r0', 'k_bond']])

        # RNA bonds
        if hasattr(self, 'rna_bonds'):
            bonds_list.append(self.rna_bonds[['a1', 'a2', 'r0', 'k_bond']])

        # Polyphosphate bonds
        if hasattr(self, 'polyphosphate_bonds'):
            bonds_list.append(self.polyphosphate_bonds[['a1', 'a2', 'r0', 'k_bond']])

        # DNA bonds (convert format)
        if hasattr(self, 'bonds'):
            bonds_dna = self.bonds.copy()
            bonds_dna = bonds_dna.rename(columns={'aai': 'a1', 'aaj': 'a2', 'r0': 'r0', 'Kb2': 'k_bond'})
            bonds_dna = bonds_dna[['a1', 'a2', 'r0', 'k_bond']]
            bonds_list.append(bonds_dna)

        # Combine and save
        if bonds_list:
            all_bonds = pd.concat(bonds_list, ignore_index=True)
            all_bonds.to_csv(file_name, index=False)
            print(f"Saved all bonds to {file_name}")
        else:
            print("No bonds found to save.")
