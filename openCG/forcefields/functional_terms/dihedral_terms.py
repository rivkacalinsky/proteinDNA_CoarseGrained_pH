import numpy as np
import pandas as pd
import openmm.unit as unit
try:
    import openmm as mm
except ImportError:
    import simtk.openmm as mm
import sys
import os

def periodic_dihedral_term(df_dihedrals, use_pbc, force_group=3):
    dihedrals = mm.PeriodicTorsionForce()
    for _, row in df_dihedrals.iterrows():
        a1 = int(row['a1'])
        a2 = int(row['a2'])
        a3 = int(row['a3'])
        a4 = int(row['a4'])
        periodicity = int(row['periodicity'])
        phi0 = row['phi0']
        k_dihedral = row['k_dihedral']
        dihedrals.addTorsion(a1, a2, a3, a4, periodicity, phi0, k_dihedral)
    dihedrals.setUsesPeriodicBoundaryConditions(use_pbc)
    dihedrals.setForceGroup(force_group)
    return dihedrals


def dna_3spn2_dihedral_term(df_dihedrals, use_pbc, force_group=18):
    dihedralForce = mm.CustomTorsionForce("""energy;
                        energy = K_periodic*(1-cs)-K_gaussian*exp(-dt_periodic^2/2/sigma^2);
                        cs = cos(dt);
                        dt_periodic = dt-floor((dt+pi)/(2*pi))*(2*pi);
                        dt = theta-t0""")
    # dihedralForce=simtk.openmm.CustomTorsionForce("theta/60.")
    dihedralForce.setUsesPeriodicBoundaryConditions(use_pbc)
    dihedralForce.addPerTorsionParameter('K_periodic')
    dihedralForce.addPerTorsionParameter('K_gaussian')
    dihedralForce.addPerTorsionParameter('sigma')
    dihedralForce.addPerTorsionParameter('t0')
    dihedralForce.addGlobalParameter('pi', np.pi)
    dihedralForce.setForceGroup(force_group)
    _af = 1 * unit.degree / unit.radian  # angle scaling factor
    # add parameters
    for i, a in df_dihedrals.iterrows():
        parameters = [a['K_dihedral'],
                        a['K_gaussian'],
                        a['sigma'],
                        (180 + a['t0']) * _af]
        particles = [a['aai'], a['aaj'], a['aak'], a['aal']]
        dihedralForce.addTorsion(*particles, parameters)

    return dihedralForce

