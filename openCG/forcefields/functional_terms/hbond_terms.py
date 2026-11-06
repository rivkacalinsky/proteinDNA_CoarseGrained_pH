import numpy as np
import pandas as pd
try:
    import openmm as mm
except ImportError:
    import simtk.openmm as mm
import sys
import os
import itertools
import openmm.unit as unit
_af = 1 * unit.degree / unit.radian  # angle scaling factor


import numpy as np
from openmm import CustomHbondForce

def excForce(self, force_group=13):
    exclusionForce = mm.CustomNonbondedForce("""energy;
                    energy=(epsilon*((sigma/r)^12-2*(sigma/r)^6)+epsilon)*step(sigma-r);
                    sigma=0.5*(sigma1+sigma2);
                    epsilon=sqrt(epsilon1*epsilon2)""")
    exclusionForce.addPerParticleParameter('epsilon')
    exclusionForce.addPerParticleParameter('sigma')
    exclusionForce.setCutoffDistance(1.8)
    exclusionForce.setForceGroup(force_group)  # There can not be multiple cutoff distance on the same force group
    if self.use_pbc:
        exclusionForce.setNonbondedMethod(exclusionForce.CutoffPeriodic)
    else:
        exclusionForce.setNonbondedMethod(exclusionForce.CutoffNonPeriodic)
    return exclusionForce
           
def crossStackingForce(self, parametersOnDonor=False, force_group=12):
    crossForce = mm.CustomHbondForce(f'''energy;
                    energy   = fdt3*fdtCS*attr/2;
                    attr     = epsilon*(1-exp(-alpha*dr))^2*step(dr)-epsilon;
                    fdt3     = max(f1*pair0t3,pair1t3);
                    fdtCS    = max(f2*pair0tCS,pair1tCS);
                    pair0t3  = step(pi+dt3)*step(pi-dt3);
                    pair0tCS = step(pi+dtCS)*step(pi-dtCS);
                    pair1t3  = step(pi/2+dt3)*step(pi/2-dt3);
                    pair1tCS = step(pi/2+dtCS)*step(pi/2-dtCS);
                    f1       = 1-cos(dt3)^2;
                    f2       = 1-cos(dtCS)^2;
                    dr       = distance(d1,a3)-sigma;
                    dt3      = rng_BP*(t3-t03);
                    dtCS     = rng_CS*(tCS-t0CS);
                    tCS      = angle(d2,d1,a3);
                    t3       = acos(cost3lim);
                    cost3lim = min(max(cost3,-0.99),0.99);
                    cost3    = sin(t1)*sin(t2)*cos(phi)-cos(t1)*cos(t2);
                    t1       = angle(d2,d1,a1);
                    t2       = angle(d1,a1,a2);
                    phi      = dihedral(d2,d1,a1,a2);
                    ''')
    if self.use_pbc:
        crossForce.setNonbondedMethod(crossForce.CutoffPeriodic)
    else:
        crossForce.setNonbondedMethod(crossForce.CutoffNonPeriodic)
    crossForce.setCutoffDistance(1.8)
    parameters = ['t03', 't0CS', 'rng_CS', 'rng_BP', 'epsilon', 'alpha', 'sigma']
    for p in parameters:
        if parametersOnDonor:
            crossForce.addPerDonorParameter(p)
        else:
            crossForce.addPerAcceptorParameter(p)
    crossForce.addGlobalParameter('pi', np.pi)
    crossForce.setForceGroup(force_group)
    return crossForce



import numpy as np
import itertools
from openmm import CustomNonbondedForce

class Exclusion:
    def __init__(self, dna, force_group=12, periodic=True, OpenCLPatch=True):
        self.dna = dna
        self.force_group = force_group
        self.periodic = periodic
        self.OpenCLPatch = OpenCLPatch
        self.reset()

    def reset(self):
        exclusionForce = CustomNonbondedForce("""energy;
            energy=(epsilon*((sigma/r)^12-2*(sigma/r)^6)+epsilon)*step(sigma-r);
            sigma=0.5*(sigma1+sigma2);
            epsilon=sqrt(epsilon1*epsilon2)""")
        exclusionForce.addPerParticleParameter('epsilon')
        exclusionForce.addPerParticleParameter('sigma')
        exclusionForce.setCutoffDistance(1.8)
        exclusionForce.setForceGroup(self.force_group)

        if self.periodic:
            exclusionForce.setNonbondedMethod(CustomNonbondedForce.CutoffPeriodic)
        else:
            exclusionForce.setNonbondedMethod(CustomNonbondedForce.CutoffNonPeriodic)

        self.force = exclusionForce

    def defineInteraction(self):
        particle_def = self.dna.particle_definition
        particle_def = particle_def[particle_def['DNA'] == self.dna.DNAtype]
        particle_def.index = particle_def['name']

        atoms = self.dna.atoms.copy()
        atoms['index'] = atoms.index
        is_dna = atoms['resname'].isin(['DA', 'DT', 'DG', 'DC'])  # Or your _dnaResidues

        for _, atom in atoms.iterrows():
            if is_dna.at[atom.name]:
                param = particle_def.loc[atom['name']]
                self.force.addParticle([param['epsilon'], param['radius']])
            else:
                self.force.addParticle([0.0, 0.1])  # dummy small sphere

        self._add_exclusions(atoms, is_dna)

    def _add_exclusions(self, atoms, is_dna):
        selection = atoms[is_dna].copy()
        selection['index'] = selection.index
        selection['neighbor'] = selection['chainID'].astype(str) + '_' + (selection['resSeq'] - 1).astype(str)
        selection.index = selection['chainID'].astype(str) + '_' + selection['resSeq'].astype(str)

        exclusions = []
        for i, neighbor_res, self_res in zip(selection['index'], selection['neighbor'], selection.index):
            try:
                for j in selection.loc[self_res, 'index']:
                    if i > j:
                        exclusions.append((j, i))
                for j in selection.loc[neighbor_res, 'index']:
                    exclusions.append((j, i))
            except KeyError:
                continue

        if self.OpenCLPatch:
            complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
            for b1, b2 in complement.items():
                idx1 = atoms[(is_dna) & (atoms['name'] == b1)].index
                idx2 = atoms[(is_dna) & (atoms['name'] == b2)].index
                for i, j in itertools.product(idx1, idx2):
                    if i > j:
                        exclusions.append((j, i))

        exclusions = list(set(exclusions))
        for i, j in exclusions:
            self.force.addExclusion(i, j)

from openmm import CustomNonbondedForce
import numpy as np
import openmm.unit as unit

class Electrostatics:
    def __init__(self, dna, force_group=13, temperature=300*unit.kelvin, salt_concentration=100*unit.millimolar,
                 periodic=True, OpenCLPatch=True):
        self.dna = dna
        self.force_group = force_group
        self.T = temperature
        self.C = salt_concentration
        self.periodic = periodic
        self.OpenCLPatch = OpenCLPatch
        self.reset()

    def reset(self):
        T = self.T
        C = self.C
        e = 249.4 - 0.788 * (T / unit.kelvin) + 7.2e-4 * (T / unit.kelvin)**2
        a = 1 - 0.2551 * (C / unit.molar) + 5.151e-2 * (C / unit.molar)**2 - 6.889e-3 * (C / unit.molar)**3
        dielectric = e * a

        kb = unit.BOLTZMANN_CONSTANT_kB
        Na = unit.AVOGADRO_CONSTANT_NA
        ec = 1.60217653e-19 * unit.coulomb
        pv = 8.8541878176e-12 * unit.farad / unit.meter

        ldby = np.sqrt(dielectric * pv * kb * T / (2.0 * Na * ec**2 * C)).in_units_of(unit.nanometer)
        denominator = (4 * np.pi * pv * dielectric / (Na * ec**2)).in_units_of(unit.kilocalorie_per_mole**-1 * unit.nanometer**-1)

        electrostaticForce = CustomNonbondedForce("""energy;
            energy=q1*q2*exp(-r/dh_length)/denominator/r;""")
        electrostaticForce.addPerParticleParameter('q')
        electrostaticForce.addGlobalParameter('dh_length', ldby)
        electrostaticForce.addGlobalParameter('denominator', denominator)
        electrostaticForce.setCutoffDistance(5.0)

        if self.periodic:
            electrostaticForce.setNonbondedMethod(CustomNonbondedForce.CutoffPeriodic)
        else:
            electrostaticForce.setNonbondedMethod(CustomNonbondedForce.CutoffNonPeriodic)

        electrostaticForce.setForceGroup(self.force_group)
        self.force = electrostaticForce

    def defineInteraction(self):
        particle_def = self.dna.particle_definition
        particle_def = particle_def[particle_def['DNA'] == self.dna.DNAtype]
        particle_def.index = particle_def['name']

        atoms = self.dna.atoms.copy()
        atoms['index'] = atoms.index
        is_dna = atoms['resname'].isin(['DA', 'DT', 'DG', 'DC'])

        for _, atom in atoms.iterrows():
            if is_dna.at[atom.name]:
                q = particle_def.loc[atom['name']]['charge']
            else:
                q = 0.0
            self.force.addParticle([q])

        self._add_exclusions(atoms, is_dna)

    def _add_exclusions(self, atoms, is_dna):
        selection = atoms[is_dna].copy()
        selection['index'] = selection.index
        selection['neighbor'] = selection['chainID'].astype(str) + '_' + (selection['resSeq'] - 1).astype(str)
        selection.index = selection['chainID'].astype(str) + '_' + selection['resSeq'].astype(str)

        exclusions = []
        for i, neighbor_res, self_res in zip(selection['index'], selection['neighbor'], selection.index):
            try:
                for j in selection.loc[self_res, 'index']:
                    if i > j:
                        exclusions.append((j, i))
                for j in selection.loc[neighbor_res, 'index']:
                    exclusions.append((j, i))
            except KeyError:
                continue

        if self.OpenCLPatch:
            complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
            for b1, b2 in complement.items():
                idx1 = atoms[(is_dna) & (atoms['name'] == b1)].index
                idx2 = atoms[(is_dna) & (atoms['name'] == b2)].index
                for i, j in itertools.product(idx1, idx2):
                    if i > j:
                        exclusions.append((j, i))

        exclusions = list(set(exclusions))
        for i, j in exclusions:
            self.force.addExclusion(i, j)

# def dna_3spn2_base_pair_term(self, use_pbc, cutoff=1.8, force_group=9):
#     "refined defenition from de Pablo's model"
#     def basePairForce():
#         pairForce = mm.CustomHbondForce('''energy;
#                         energy=rep+1/2*(1+cos(dphi))*fdt1*fdt2*attr;
#                         rep  = epsilon*(1-exp(-alpha*dr))^2*(1-step(dr));
#                         attr = epsilon*(1-exp(-alpha*dr))^2*step(dr)-epsilon;
#                         fdt1 = max(f1*pair0t1,pair1t1);
#                         fdt2 = max(f2*pair0t2,pair1t2);
#                         pair1t1 = step(pi/2+dt1)*step(pi/2-dt1);
#                         pair1t2 = step(pi/2+dt2)*step(pi/2-dt2);
#                         pair0t1 = step(pi+dt1)*step(pi-dt1);
#                         pair0t2 = step(pi+dt2)*step(pi-dt2);
#                         f1 = 1-cos(dt1)^2;
#                         f2 = 1-cos(dt2)^2;
#                         dphi = dihedral(d2,d1,a1,a2)-phi0;
#                         dr    = distance(d1,a1)-sigma;
#                         dt1   = rng*(angle(d2,d1,a1)-t01);
#                         dt2   = rng*(angle(a2,a1,d1)-t02);''')
#         if use_pbc:
#             pairForce.setNonbondedMethod(pairForce.CutoffPeriodic)
#         else:
#             pairForce.setNonbondedMethod(pairForce.CutoffNonPeriodic)
#         pairForce.setCutoffDistance(cutoff)  # Paper
#         pairForce.addPerDonorParameter('phi0')
#         pairForce.addPerDonorParameter('sigma')
#         pairForce.addPerDonorParameter('t01')
#         pairForce.addPerDonorParameter('t02')
#         pairForce.addPerDonorParameter('rng')
#         pairForce.addPerDonorParameter('epsilon')
#         pairForce.addPerDonorParameter('alpha')
#         pairForce.addGlobalParameter('pi', np.pi)
#         pairForce.setForceGroup(force_group)
#         return pairForce
    
#     basePairForces = {}
#     # print(self.pair_definition)
#     pair_definition = self.pair_definition[self.pair_definition['DNA'] == self.DNAtype]
#     for i, pair in pair_definition.iterrows():
#         basePairForces.update({i: basePairForce()})
#     return basePairForces
#     #add exclusions

# def dna_3spn2_base_pair_termExc(self, use_pbc, force_group=22):
#     _dnaResidues = ['DA', 'DC', 'DT', 'DG']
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

def dna_3spn2_base_pair_term(use_pbc, cutoff=1.8, force_group=9):
    """
    Need to add donors, acceptors, and set exclusions after running this function. 
    """
    base_pairs = mm.CustomHbondForce(f'''energy;
                 energy=rep+1/2*(1+cos(dphi))*fdt1*fdt2*attr;
                 rep  = epsilon*(1-exp(-alpha*dr))^2*(1-step(dr));
                 attr = epsilon*(1-exp(-alpha*dr))^2*step(dr)-epsilon;
                 fdt1 = max(f1*pair0t1,pair1t1);
                 fdt2 = max(f2*pair0t2,pair1t2);
                 pair1t1 = step({np.pi}/2+dt1)*step({np.pi}/2-dt1);
                 pair1t2 = step({np.pi}/2+dt2)*step({np.pi}/2-dt2);
                 pair0t1 = step({np.pi}+dt1)*step({np.pi}-dt1);
                 pair0t2 = step({np.pi}+dt2)*step({np.pi}-dt2);
                 f1 = 1-cos(dt1)^2;
                 f2 = 1-cos(dt2)^2;
                 dphi = dihedral(d2,d1,a1,a2)-phi0;
                 dr = distance(d1,a1)-sigma;
                 dt1 = rng*(angle(d2,d1,a1)-t01);
                 dt2 = rng*(angle(a2,a1,d1)-t02);''')
    parameters = ['phi0', 'sigma', 't01', 't02', 'rng', 'epsilon', 'alpha']
    for p in parameters:
        base_pairs.addPerDonorParameter(p)
    base_pairs.addGlobalParameter('pi', np.pi)
    if use_pbc:
        base_pairs.setNonbondedMethod(base_pairs.CutoffPeriodic)
    else:
        base_pairs.setNonbondedMethod(base_pairs.CutoffNonPeriodic)
    base_pairs.setCutoffDistance(cutoff)
    base_pairs.setForceGroup(force_group)
    return base_pairs


def dna_3spn2_cross_stacking_term(use_pbc, cutoff=1.8, force_group=10):
    """
    Need to add donors, acceptors, and set exclusions after running this function. 
    
    Some notes about the expression:
        t3 is the angle composed of vector d1-d2 and a1-a2. 
        In this version, each (atom1, atom2, atom3) group only act as either donor or acceptor. 
        
    """
    cross_stackings = mm.CustomHbondForce(f'''energy;
                                          energy=fdt3*(fdtCS1*attr1+fdtCS2*attr2)/2;
                                          attr1=epsilon1*(1-exp(-alpha1*dr1))^2*step(dr1)-epsilon1;
                                          attr2=epsilon2*(1-exp(-alpha2*dr2))^2*step(dr2)-epsilon2;
                                          fdt3=max(f3*pair0t3,pair1t3);
                                          fdtCS1=max(f1*pair0tCS1,pair1tCS1);
                                          fdtCS2=max(f2*pair0tCS2,pair1tCS2);
                                          pair0t3=step({np.pi}+dt3)*step({np.pi}-dt3);
                                          pair0tCS1=step({np.pi}+dtCS1)*step({np.pi}-dtCS1);
                                          pair0tCS2=step({np.pi}+dtCS2)*step({np.pi}-dtCS2);
                                          pair1t3=step({np.pi}/2+dt3)*step({np.pi}/2-dt3);
                                          pair1tCS1=step({np.pi}/2+dtCS1)*step({np.pi}/2-dtCS1);
                                          pair1tCS2=step({np.pi}/2+dtCS2)*step({np.pi}/2-dtCS2);
                                          f1=1-cos(dtCS1)^2;
                                          f2=1-cos(dtCS2)^2;
                                          f3=1-cos(dt3)^2;
                                          dr1=distance(d1,a3)-sigma1;
                                          dr2=distance(a1,d3)-sigma2;
                                          dt3=rng_BP*(t3-t03);
                                          dtCS1=rng_CS1*(tCS1-t0CS1);
                                          dtCS2=rng_CS2*(tCS2-t0CS2);
                                          tCS1=angle(d2,d1,a3);
                                          tCS2=angle(a2,a1,d3);
                                          t3=acos(cost3lim);
                                          cost3lim=min(max(cost3,-0.99),0.99);
                                          cost3=sin(t1)*sin(t2)*cos(phi)-cos(t1)*cos(t2);
                                          t1=angle(d2,d1,a1);
                                          t2=angle(d1,a1,a2);
                                          phi=dihedral(d2,d1,a1,a2);
                                          ''')
    donor_parameters = ['t0CS2', 'rng_CS2', 'epsilon2', 'alpha2', 'sigma2']
    acceptor_parameters = ['t03', 't0CS1', 'rng_CS1', 'rng_BP', 'epsilon1', 'alpha1', 'sigma1']
    for p in donor_parameters:
        cross_stackings.addPerDonorParameter(p)
    for p in acceptor_parameters:
        cross_stackings.addPerAcceptorParameter(p)
    if use_pbc:
        cross_stackings.setNonbondedMethod(cross_stackings.CutoffPeriodic)
    else:
        cross_stackings.setNonbondedMethod(cross_stackings.CutoffNonPeriodic)
    cross_stackings.setCutoffDistance(cutoff)
    cross_stackings.setForceGroup(force_group)
    return cross_stackings


def legacy_dna_3spn2_cross_stacking_term(use_pbc, cutoff=1.8, force_group=10):
    """
    Need to add donors, acceptors, and set exclusions after running this function.  
    """
    cross_stackings = mm.CustomHbondForce(f'''energy;
                      energy   = fdt3*fdtCS*attr/2;
                      attr     = epsilon*(1-exp(-alpha*dr))^2*step(dr)-epsilon;
                      fdt3     = max(f1*pair0t3,pair1t3);
                      fdtCS    = max(f2*pair0tCS,pair1tCS);
                      pair0t3  = step({np.pi}+dt3)*step({np.pi}-dt3);
                      pair0tCS = step({np.pi}+dtCS)*step({np.pi}-dtCS);
                      pair1t3  = step({np.pi}/2+dt3)*step({np.pi}/2-dt3);
                      pair1tCS = step({np.pi}/2+dtCS)*step({np.pi}/2-dtCS);
                      f1       = 1-cos(dt3)^2;
                      f2       = 1-cos(dtCS)^2;
                      dr       = distance(d1,a3)-sigma;
                      dt3      = rng_BP*(t3-t03);
                      dtCS     = rng_CS*(tCS-t0CS);
                      tCS      = angle(d2,d1,a3);
                      t3       = acos(cost3lim);
                      cost3lim = min(max(cost3,-0.99),0.99);
                      cost3    = sin(t1)*sin(t2)*cos(phi)-cos(t1)*cos(t2);
                      t1       = angle(d2,d1,a1);
                      t2       = angle(d1,a1,a2);
                      phi      = dihedral(d2,d1,a1,a2);''')
    parameters = ['t03', 't0CS', 'rng_CS', 'rng_BP', 'epsilon', 'alpha', 'sigma']
    for p in parameters:
        cross_stackings.addPerAcceptorParameter(p)
    if use_pbc:
        cross_stackings.setNonbondedMethod(cross_stackings.CutoffPeriodic)
    else:
        cross_stackings.setNonbondedMethod(cross_stackings.CutoffNonPeriodic)
    cross_stackings.setCutoffDistance(cutoff)
    cross_stackings.setForceGroup(force_group)
    return cross_stackings
    
    
