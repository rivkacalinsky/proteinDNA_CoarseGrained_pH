#!/usr/bin/env python
# coding: utf-8

import sys
import pandas as pd
import argparse
import random
from copy import deepcopy
import numpy as np
import os
from typing import List
import mdtraj as md
import shutil  # for moving files
# Adding the path to 'openabc' folder in sys.path to prioritize local modules
from openCG.forcefields.upPipi_model import UpPipiModel
from openCG.forcefields.parsers import UpPipiProteinParser, UpPipiDNAParser,UpPipiProteinDNAParser
from openCG.utils.insert import insert_molecules_fixed
from openCG.utils.charging_by_pKa import determine_charge, update_residue_charges, init_mm_framework, protonation_decision
from openCG.utils.helper_functions import atomistic_pdb_to_ca_pdb
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import contextlib
import io
# /trajectories/rivka/projects/openmm/IDPH/noprolines/K25proj/pKa6.3plusIP20.67/
# Define ANSI escape codes for colors
class Colors:
    BLUE = "\033[94m"   # Label color
    GREEN = "\033[92m"  # Normal values
    RED = "\033[91m"    # None values
    RESET = "\033[0m"   # Reset color
# from sympy.solvers import solve
# from sympy import symbols
_amino_acid_1_letter_to_3_letters_dict = dict(A='ALA', R='ARG', N='ASN', D='ASP', C='CYS', 
                                              Q='GLN', E='GLU', G='GLY', H='HIE', I='ILE', 
                                              L='LEU', K='LYS', M='MET', F='PHE', P='PRO', 
                                              S='SER', T='THR', W='TRP', Y='TYR', V='VAL',O='HIP')

_amino_acid_3_letters_to_1_letter_dict = {v: k for k, v in _amino_acid_1_letter_to_3_letters_dict.items()}
def extract_force_group_energies(simulation, force_groups):
    state = simulation.context.getState(getEnergy=True, groups=set(force_groups))
    group_energy = state.getPotentialEnergy()
    return group_energy

class GroupEnergyReporter:
    def __init__(self, file, reportInterval, groups):
        self._out = open(file, 'w')
        self._reportInterval = reportInterval
        self._groups = groups
        # header
        header = "Step\t" + "\t".join([f"Group{i}_Energy(kJ/mol)" for i in groups]) + "\n"
        self._out.write(header)

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        # (steps, needPositions, needVelocities, needForces, needEnergy, extraFile)
        return (steps, False, False, False, True, None)

    def report(self, simulation, state):
        step = simulation.currentStep
        energies = []
        for g in self._groups:
            e = simulation.context.getState(getEnergy=True, groups={g}).getPotentialEnergy()
            energies.append(e.value_in_unit(unit.kilojoule_per_mole))
        line = f"{step}\t" + "\t".join(f"{e:.3f}" for e in energies) + "\n"
        self._out.write(line)
        self._out.flush()

def run_simulation(path_to_FA_protein,output_trajectory,temp,salt,structured_ranges,sh_factor,steps_total,DNA_length,
                   check_frequency,output_log_path,output_charges_path,input_pH,input_titrable_indices,change_His_flag,
                   charged_indices,is_dna_specific,his0contactEpsilon,hisPluscontactEpsilon,
                   epsilon_scale,deviceIndex=0,addPKAconst=0,addPKAconstIndices=[],idp_sequence="X",hisPlusEpsilonIndices=[]):
    
    """~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ INITIALIZATION ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~"""
    print("~~~~~~~~~~~~~~~ INITIALING SIMULATION ~~~~~~~~~~~~~~~~","\n")
    box_length = 30
    
    path_to_CG_protein  = path_to_FA_protein[:-4]+'_CA.pdb'
    dna_aa = './DNA_AA.pdb'
    path_to_DNA      = './DNA_ca.pdb'
    init_structure      = './TOP.pdb'

    if idp_sequence=="X":
        # extract from PDB
        ca_atoms = atomistic_pdb_to_ca_pdb(path_to_FA_protein, path_to_CG_protein, write_TER=False, charged_indices=[], return_atoms=True)
        prot_sequence = ''
        for atom in ca_atoms:
            prot_sequence += _amino_acid_3_letters_to_1_letter_dict[atom]
    else:
        prot_sequence = idp_sequence
    print(f"{Colors.BLUE}sequence extracted: {prot_sequence}{Colors.RESET}")
    prot_sequence = prot_sequence.replace('O','H') # ensure HIP is treated as HIS

    # if His can change, Let's update the charges
    if change_His_flag:
        charges_data = []
        charges_initial = {'step': 0}
        titratable_indices = []

        # Initialize titratable residues and charge data
        for i, res in enumerate(prot_sequence):
            # if res in ['H', 'D', 'E', 'K','Y']:
            # if input_titrable_indices is provided (not empty) than read from it, otherwise read all His residues as titriable!
            if i in input_titrable_indices or input_titrable_indices == []:
                if res in ['H']: #,'D','E']:
                    titratable_indices.append(i)
                    charges_initial[f"{i+1}_{res}"] = determine_charge(res, i , charged_indices)

        # charges data contains the initial/input charge configuration
        charges_data.append(charges_initial)
    if not idp_sequence=="X":
        protein_top = UpPipiProteinParser.from_sequence(prot_sequence,path_to_FA_protein,default_parse=False) # create file
    def parse_molecules(path_to_FA_protein, path_to_CG_protein,charged_indices,DNA_length,prot_sequence,init_structure,path_to_DNA,step_num=-1,idp_sequence=idp_sequence):
        #parse the protein
        protein_top = UpPipiProteinParser.from_atomistic_pdb(path_to_FA_protein, path_to_CG_protein, write_TER=True,default_parse=False,charged_indices=charged_indices)

        if len(structured_ranges)<1:
            # trear as fully disordered
            print('Protein is fully disordered')
            protein_top.parse_mol(sequence=prot_sequence,get_native_pairs=True,use_pbc=False, box=np.array([box_length, box_length, box_length, 90, 90, 90]),structured_ranges=structured_ranges,first_step=step_num<0)
        else:
            # treat as partially structured
            protein_top.parse_mol(sequence=None,get_native_pairs=True,use_pbc=False, box=np.array([box_length, box_length, box_length, 90, 90, 90]),structured_ranges=structured_ranges,first_step=step_num<0)
        # add DNA
        if DNA_length > 0:
            # DNA_parser=UpPipiDNAParser.fromCoarsePDB(path_to_DNA)
            DNA_parser=UpPipiDNAParser.fromPDB(dna_aa,output_pdb=path_to_DNA)

            insert_molecules_fixed(
            new_pdb=path_to_CG_protein, 
            output_pdb=init_structure, 
            existing_pdb=path_to_DNA, 
            # zShift=[10,-10,3],#-5,  # Shift DNA by 30 Å upwards
            zShift=[0,0,0],
            write_TER=True)

            DNA_parser.assign_mass_to_DNA_atoms()

        else:
            DNA_parser = None
            os.system(f"cp {path_to_CG_protein} {init_structure}")
        top = app.PDBFile(init_structure).getTopology()
        coordinates = app.PDBFile(init_structure).getPositions()
        return protein_top, DNA_parser, top, coordinates, prot_sequence
    
    protein_top, DNA_parser, top, init_coordinates, prot_sequence = parse_molecules(path_to_FA_protein, path_to_CG_protein,charged_indices,DNA_length,prot_sequence,init_structure,path_to_DNA)
    print("\n")
    print("\n")
    """~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ ADDING POTENTIALS TO SIMULATION ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~"""
    print("~~~~~~~~~~~~~~~ SIMULATION POTENTIALS~~~~~~~~~~~~~~~~","\n")
    def init_simulation(
    top,
    protein_top,
    DNA_parser,
    temp,
    salt,
    sh_factor,
    structured_ranges,
    is_first=False,
    is_dna_specific=True,
    neutral_his_indices=None,
    charged_his_indices=None,
    contactEpsilon=0.0,
    contactHisPlusEpsilon=None,
    epsilon_scale=1.0,
):
        neutral_his_indices = (
            [] if neutral_his_indices is None
            else list(neutral_his_indices)
        )

        charged_his_indices = (
            [] if charged_his_indices is None
            else list(charged_his_indices)
        )

        contactHisPlusEpsilon = (
            [] if contactHisPlusEpsilon is None
            else list(contactHisPlusEpsilon)
        )
        charged_set = {int(i) for i in charged_his_indices}
    # def init_simulation(top,protein_top,DNA_parser,temp,salt,sh_factor,structured_ranges,is_first=False,is_dna_specific=True,neutral_his_indices=[],contactEpsilon=0,contactHisPlusEpsilon=4.2, epsilon_scale=1.0):

        simulation = UpPipiModel()
        
        if DNA_parser is not None:
            simulation.append_mol(DNA_parser)
        simulation.append_mol(protein_top)
        # print(simulation.atoms)
        simulation.create_system(top, use_pbc=False, box_a=box_length, box_b=box_length, box_c=box_length)
        
        
        if DNA_parser is not None:
            ####### DNA native based ####################
            simulation.add_DNA_bonds(force_group=7)
            simulation.add_DNA_angles(force_group=8)
            simulation.add_DNA_dihedrals(force_group=9)
            simulation.add_DNA_stackings(force_group=10)

            simulation.add_DNA_base_pairing(force_group=11)
            simulation.add_DNA_cross_stacking(force_group=12)
            n_dna = len(DNA_parser.atoms)
            if is_first:
                if is_dna_specific:
                ####### DNA native based ####################
                    native_dna_pairs = UpPipiProteinDNAParser()
                    bound_dna_path = "./bound_DNA_cg.pdb"
                    bound_aa = "./bound_DNA_AA.pdb"
                    UpPipiProteinDNAParser.parse_protein_dna(native_dna_pairs,pdb_aa_path=bound_aa,top_ca_path=bound_dna_path,epsilon_scale=epsilon_scale)

                    # UpPipiProteinDNAParser.parse_protein_dna(native_dna_pairs,pdb_path=bound_dna_path)
                    simulation.native_dna_bonds = native_dna_pairs.native_dna_bonds
                    simulation.native_dna_bonds.to_csv('tmp_native_dna_pairs.csv', index=False)
                exc_nonbondedn_df = simulation.addNonBondedExclusions(DNA_parser)
                exc_dna_exclusions = exc_nonbondedn_df.drop_duplicates()
                
        else:
            n_dna = 0
            exc_dna_exclusions = []
        prot_sequence = ''
        for atom in protein_top.atoms['resname']:
            # print(atom)
            prot_sequence += _amino_acid_3_letters_to_1_letter_dict[atom]
        prot_sequence = prot_sequence.replace('O','H')
        if is_first:
            wf_exclusions = []
            
            pos_indices = []
            for res_id,res in enumerate(prot_sequence):
                if res in ['H','R','K','D','E','W','Y','F']:
                    pos_indices.append(res_id)
            # not only for structured regions but all along protein add i+1,i+2 excusions
            for i in range(len(prot_sequence)+n_dna):
                if i+1<len(prot_sequence)+n_dna:
                    wf_exclusions.append({'a1': i, 'a2': i+1})
                if i+2<len(prot_sequence)+n_dna:
                    wf_exclusions.append({'a1': i, 'a2': i+2})
                # if i+3<len(prot_sequence)+n_dna:
                #     wf_exclusions.append({'a1': i, 'a2': i+3})
            # remove the exclusions that contain protein and DNA consequitive indices, 
            # for instance if last dna atom=189 and first protein atom=190, remove 189-190 and 188-190, 189-191 exclusions
            if n_dna>0:
                if {'a1': n_dna-1, 'a2': n_dna} in wf_exclusions:
                    wf_exclusions.remove({'a1': n_dna-1, 'a2': n_dna})
                if {'a1': n_dna-2, 'a2': n_dna} in wf_exclusions:
                    wf_exclusions.remove({'a1': n_dna-2, 'a2': n_dna})
                # if {'a1': n_dna-3, 'a2': n_dna} in wf_exclusions:
                #     wf_exclusions.remove({'a1': n_dna-3, 'a2': n_dna})
                if {'a1': n_dna-1, 'a2': n_dna+1} in wf_exclusions:
                    wf_exclusions.remove({'a1': n_dna-1, 'a2': n_dna+1})
                if {'a1': n_dna-2, 'a2': n_dna+1} in wf_exclusions:
                    wf_exclusions.remove({'a1': n_dna-2, 'a2': n_dna+1})

            for pair in structured_ranges:
                for i in range(pair[0]+n_dna,pair[1]+n_dna):
                    for j in range(i+1,pair[1]+1+n_dna):
                        # add 0 and indices 1,2 to exclusions anyways
                        if j-i >2:
                            if (i-n_dna in pos_indices) and (j-n_dna in pos_indices):
                                continue
                        wf_exclusions.append({'a1': i, 'a2': j})
            # add protein-protein native bonds to exclusions from repulsion term
            if len(structured_ranges)>0:
                # print("@@@@@@@@@@@@@@@@@@@@@@@@@@@")
                #run over native bonds and add His excllusive pairs
                for row_id, row in protein_top.native_pairs.iterrows():
                    a1 = row['a1'] + n_dna
                    a2 = row['a2'] + n_dna
                    
                    if not int(a1)-n_dna in pos_indices or not int(a2)-n_dna in pos_indices:
                        print('Adding native pair to exclusions:',a1,a2)
                        wf_exclusions.append({'a1': a1, 'a2': a2})

            if DNA_parser is not None and is_dna_specific:
                #add dna_protein_bonds to exclusions as they get 12 10 potential, it is not with phosphates!!
                for row_id, row in simulation.native_dna_bonds.iterrows():
                    a1 = row['a1'] 
                    a2 = row['a2']
                    if not int(a1)-n_dna in pos_indices or not int(a2)-n_dna in pos_indices:
                        wf_exclusions.append({'a1': a2, 'a2': a1})
            wf_exclusions = pd.DataFrame(wf_exclusions)
            wf_exclusions = wf_exclusions.drop_duplicates()
            wf_exclusions.to_csv('tmp_wf_exclusions.csv', index=False)
            exc_dna_exclusions = pd.DataFrame(exc_dna_exclusions)
            exc_dna_exclusions.to_csv('tmp_exc_dna_exclusions.csv', index=False)
        else: #not first time so skip calculating exclusions
            wf_exclusions = pd.read_csv('tmp_wf_exclusions.csv')
            if DNA_parser is not None:
                exc_dna_exclusions = pd.read_csv('tmp_exc_dna_exclusions.csv')
            else:
                exc_dna_exclusions = []
        simulation.parse_all_exclusions(exclusions_df=wf_exclusions, polyP_exc_df=exc_dna_exclusions)
        if DNA_parser is not None:
            def assign_charge(row):
                if pd.isna(row['type']):
                    return row['charge']  # Keep current charge
                elif row['type'] == 'P':
                    return -1.0
                else:
                    return 0.0
            # if change_His_flag:
            # add n_dna to all his indices
            n_dna = len(DNA_parser.atoms)
            neutral_his_indices = [i+n_dna for i in neutral_his_indices]
             
            # read the native_dna_pairs.csv and remove the indices of neutral his
            native_dna_pairs = pd.read_csv('tmp_native_dna_pairs.csv')
            default_charged_his_epsilon = 4.2

            specific_his_indices = [
                int(i) for i in hisPlusEpsilonIndices
            ]

            specific_his_epsilons = [
                float(e) for e in contactHisPlusEpsilon
            ]

            if len(specific_his_indices) != len(specific_his_epsilons):
                raise ValueError(
                    "--hisPlusEpsilonIndices and "
                    "--HisPlusContactEpsilon must have the same length."
                )

            his_plus_epsilon_map = dict(
                zip(specific_his_indices, specific_his_epsilons)
            )

            charged_set = {
                int(i) for i in charged_his_indices
            }

            all_his_indices = [
                i
                for i, residue in enumerate(prot_sequence)
                if residue == "H"
            ]

            for his_idx in all_his_indices:
                shifted_his_idx = his_idx + n_dna

                if his_idx in charged_set:
                    epsilon_value = his_plus_epsilon_map.get(
                        his_idx,
                        default_charged_his_epsilon,
                    )
                    state_label = "charged"
                else:
                    epsilon_value = float(contactEpsilon)
                    state_label = "neutral"

                mask = (
                    native_dna_pairs["a1"].eq(shifted_his_idx)
                    | native_dna_pairs["a2"].eq(shifted_his_idx)
                )

                native_dna_pairs.loc[mask, "epsilon"] = epsilon_value

                print(
                    f"His {his_idx}: state={state_label}, "
                    f"epsilon={epsilon_value}, "
                    f"contacts={int(mask.sum())}"
                )

            native_dna_pairs.to_csv('native_dna_pairs.csv', index=False)
            simulation.atoms['charge'] = simulation.atoms.apply(assign_charge, axis=1)
            if is_dna_specific:
                simulation.native_dna_bonds = pd.read_csv('native_dna_pairs.csv')
                simulation.add_native_dna_bonds(force_group=16)

        # sh_factor = 1.1
        simulation.add_DNA_exclusion(force_group=13)
        protein_dna_repulsions = []
        # find all DNA and protein atom combinations and add to proteinDNA_repulsions
        for dna_atom in range(n_dna):
            for prot_atom in range(n_dna, len(prot_sequence)+n_dna):
                protein_dna_repulsions.append([dna_atom, prot_atom, 4.2, 0.4])
        simulation.protein_dna_repulsions = pd.DataFrame(protein_dna_repulsions, columns=['a1', 'a2', 'epsilon', 'sigma'])

        simulation.add_contacts(gamma=sh_factor,cationpi_factor=1.0, force_group=2)
        simulation.add_protein_bonds(force_group=1) 
        simulation.add_protein_angles(force_group=4)
        simulation.add_protein_dna_repulsions(force_group=15)
        # simulation.save_bonds()
  
        if salt < 0.101:
            cutoff = 5.0*unit.nanometer
            print(cutoff)
        else:
            cutoff=3.5*unit.nanometer
            print(f"Add electrostatic cutoff: {cutoff}")

        
        simulation.add_dh_potential(salt_conc=salt, temp=temp, cutoff=cutoff, force_group=3,dielectric_water=80.0)
        
        if len(structured_ranges)>0:
            simulation.add_protein_dihedrals(force_group=5)
            simulation.add_repulsions(force_group=9)
            simulation.add_native_pairs(force_group=6)
        
        return simulation
    
    #initally all His should be neutral 
    # if change_His_flag:
        # if His can change, Let's update the charges
    neutral_his = []
    for i, res in enumerate(prot_sequence):
        if res == 'H' and not i in charged_indices:
            neutral_his.append(i)
    simulation = init_simulation(
    top,
    protein_top,
    DNA_parser,
    temp,
    salt,
    sh_factor,
    structured_ranges,
    is_first=True,
    is_dna_specific=is_dna_specific,
    neutral_his_indices=neutral_his,
    charged_his_indices=charged_indices,
    contactEpsilon=his0contactEpsilon,
    contactHisPlusEpsilon=hisPluscontactEpsilon,
    epsilon_scale=epsilon_scale,
    )
    # simulation = init_simulation(top,protein_top,DNA_parser,temp,salt,sh_factor,structured_ranges,is_first=True,is_dna_specific=is_dna_specific,neutral_his_indices=neutral_his,contactEpsilon=his0contactEpsilon,contactHisPlusEpsilon=hisPluscontactEpsilon,epsilon_scale=epsilon_scale)
    """~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ SETTINGS ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~"""
    print("\n")
    print("~~~~~~~~~~~~~~~ SIMULATION SETTINGS ~~~~~~~~~~~~~~~~","\n")

    # simulation settings
    temperature = temp * unit.kelvin
    friction_coeff = 1 / unit.picosecond
    timestep = 5 * unit.femtosecond
    output_interval = 10000 #00
    
    print(f"{Colors.BLUE}Temperature: {temperature}")
    print(f"Friction coefficient: {friction_coeff}")
    print(f"Timestep: {timestep}")
    print(f"Output interval: {output_interval}")
    print(f"Total number of steps: {steps_total}{Colors.RESET}")
    print("\n")

    """~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ MINIMIZATION ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~"""
    print("~~~~~~~~~~~~~~~ MINIMIZING ENERGY ~~~~~~~~~~~~~~~~","\n")
    print("\n")

    integrator = mm.LangevinMiddleIntegrator(temperature, friction_coeff, timestep)
    platform = mm.Platform.getPlatformByName("OpenCL")
    system = app.Simulation(top, simulation.system, integrator, platform, {'Precision': 'mixed', 'DeviceIndex': str(deviceIndex)})
    system.context.setPositions(init_coordinates)
    system.minimizeEnergy()
    
    print(f"{Colors.GREEN}Minimization was successfull{Colors.RESET}")
    print("\n")

    """~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ SIMULATION ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~"""
    print("~~~~~~~~~~~~~~~ RUNNING SIMULATION ~~~~~~~~~~~~~~~~","\n")

    dcd_reporter = app.DCDReporter(output_trajectory, output_interval) 
    system.reporters.append(dcd_reporter)
    state_data_reporter = app.StateDataReporter(sys.stdout, output_interval, step=True, time=True, potentialEnergy=True, 
                                               kineticEnergy=False, totalEnergy=False,  temperature=True, speed=True,  
                                               progress=True, totalSteps=steps_total, remainingTime=True, separator='\t')
    system.reporters.append(state_data_reporter)
    # choose which groups you care about
    groups_to_save = [3, 16]  

    # # Assign groups to all forces
    # for i, f in enumerate(system.getForces()):
    #     f.setForceGroup(i)

    # Log group 2 and 3 energies
    system.reporters.append(GroupEnergyReporter("group_energies.log", output_interval, groups_to_save))


    system.reporters.append(app.StateDataReporter("output.log",
       output_interval,   # number of steps between each save.
       step = True,             # writes the step number to each line
       time = True,             # writes the time (in ps)
       potentialEnergy = True,  # writes potential energy of the system (KJ/mole)
       kineticEnergy = False,    # writes the kinetic energy of the system (KJ/mole)
       totalEnergy = False,      # writes the total energy of the system (KJ/mole)
       temperature = True,      # writes the temperature (in K)
       volume = False,           # writes the volume (in nm^3)
       density = True,          # writes the density (in g/mL
       speed=True,
       progress=True, 
       totalSteps=steps_total, 
       remainingTime=True, 
       separator='\t'))         
    # system.reporters.append(app.CheckpointReporter('restart.chk', output_interval))
    if not change_His_flag:
        system.step(steps_total)
    else:
        # His charge is allowed to fluctuate according to the pH
        print(f"{Colors.RED}His charge is allowed to fluctuate{Colors.RESET}")
        # Note that so far an updated PDB TOP with initially charged indices has been created, a simulation obbject has been created and system was minimized with charges

        # Now we need to run iterative simulation with protonation state checks and log results efficiently. 
        # Using the pH value provided and charging_by_pKa.py module
        protonation_log_data = []

        for step in range(0, steps_total, check_frequency):
            print(f'\n--- Running simulation step: {step} ---')

            # Run the simulation for `check_frequency` steps at a time
            system.step(check_frequency)

            # Extract energies at the end of the current block
            curr_electrostatic = extract_force_group_energies(system, [3])
            curr_shortrange = extract_force_group_energies(system, [2])
            curr_dna_contacts = extract_force_group_energies(system, [16]) if DNA_parser is not None else 0*unit.kilojoule_per_mole
            print(f"{Colors.BLUE}Curruent Elec energy after step {step}: {curr_electrostatic}")
            print(f"Curruent Lj energy after step {step}: {curr_shortrange}{Colors.RESET}")
            # print(f"{Colors.RED}Curruent DNA contacts energy after step {step}: {curr_dna_contacts}{Colors.RESET}")

            # Random protonation/deprotonation suggetion
            random_index = random.choice(titratable_indices)
            proposed_charges = deepcopy(charged_indices)
            if random_index in proposed_charges:
                proposed_charges.remove(random_index)
            else:
                proposed_charges.append(random_index)

            print(f"{Colors.BLUE}Randomly selected residue index: {random_index}")
            print(f"Proposed charges: {proposed_charges}{Colors.RESET}")
            ca_pdb_proposed = f'./proposed_structure_step{step}.pdb'

            # Extract current positions and velocities from the propagated system
            state = system.context.getState(getPositions=True, getVelocities=True)
            last_positions = state.getPositions()
            last_velocities = state.getVelocities()

            update_residue_charges(updated_lines=[], charged_indices=proposed_charges, coordinates=[],ca_pdb_filepath=path_to_CG_protein,new_pdb_path=ca_pdb_proposed)

            with contextlib.redirect_stdout(io.StringIO()):
                protein_top, DNA_parser, top, coordinates, prot_sequence=parse_molecules(ca_pdb_proposed, ca_pdb_proposed,proposed_charges,DNA_length,prot_sequence,init_structure=f'TOP{step}.pdb',path_to_DNA=path_to_DNA,step_num=step)
            # try:

            # Use the new PDB file to initialize a new simulation system for testing
            # top = app.PDBFile(ca_pdb_proposed).getTopology()
            # supress output
            neutral_his_indices = []
            if change_His_flag:
                for idx,res in enumerate(prot_sequence):
                    if res == 'H':
                        # check if this his is not proposed charged
                        if idx not in proposed_charges:
                            neutral_his_indices.append(idx)
            print(f"{Colors.RED}Neutral His indices: {neutral_his_indices}{Colors.RESET}") 
            with contextlib.redirect_stdout(io.StringIO()):
                #extract neutral His indices
                
                
                # simulation_proposed = init_simulation(top,protein_top,DNA_parser,temp,salt,sh_factor,structured_ranges, is_first=False,is_dna_specific=is_dna_specific,neutral_his_indices=neutral_his_indices,contactEpsilon=his0contactEpsilon,contactHisPlusEpsilon=hisPluscontactEpsilon,epsilon_scale=epsilon_scale)
                simulation_proposed = init_simulation(
                top,
                protein_top,
                DNA_parser,
                temp,
                salt,
                sh_factor,
                structured_ranges,
                is_first=False,
                is_dna_specific=is_dna_specific,
                neutral_his_indices=neutral_his_indices,
                charged_his_indices=proposed_charges,
                contactEpsilon=his0contactEpsilon,
                contactHisPlusEpsilon=hisPluscontactEpsilon,
                epsilon_scale=epsilon_scale,
                )
            # Reinitialize the new system with updated protonation states for testing
            temp_system = init_mm_framework(
                simulation=simulation_proposed,
                topology=top,
                coordinates=last_positions,
                temperature=temperature,
                friction_coeff=friction_coeff,
                timestep=timestep,
                minimizeEner=False,
                deviceidx=deviceIndex
            )

            if step >= check_frequency:
                # Set velocities and run the new system for **1 step** to test the energy
                # temp_system.context.setVelocities(last_velocities)
                # temp_system.step(1)  # Run the test system for 1 step
                temp_system.context.setVelocities(last_velocities)
            # Calculate the energy in the first step of the new system
            proposed_electrostatic = extract_force_group_energies(temp_system, [3])
            proposed_shortrange = extract_force_group_energies(temp_system, [2])
            proposed_dna_contacts = extract_force_group_energies(temp_system, [16]) if DNA_parser is not None else 0*unit.kilojoule_per_mole
            # if DNA_parser is not None:
            #     n_dna = len(DNA_parser.atoms)
            # else: 
            #     n_dna = 0
            # Print energy to verify system update
            
            print(f"Proposed Elec energy after step {step}: {proposed_electrostatic}")
            print(f"Proposed Lj energy after step {step}: {proposed_shortrange}")
            #print in orange
            print(f"{Colors.RED}Change in Proposed DNA contacts energy after step {step}: {proposed_dna_contacts-curr_dna_contacts}{Colors.RESET}")
            # extract current charges/identities of i+2 and i-2 neighbors including His that is not flipping now!
            if not len(prot_sequence) > random_index + 2:
                print(f"Index {random_index} is not a valid index for i+2 charge determination.")
                i_plus_2_charge = 0
            else:
                i_plus_2_charge = determine_charge(prot_sequence[random_index+2], random_index + 2, charged_indices)
            if random_index < 2:
                print(f"Index {random_index} is not a valid index for i-2 charge determination.")
                i_minus_2_charge = 0
            else:
                i_minus_2_charge = determine_charge(prot_sequence[random_index-2], random_index - 2, charged_indices)
            # check proposed indice if in addConstIndices and update the constant 
            addPKAconstDec = addPKAconst if random_index in addPKAconstIndices else 0
            if not len(prot_sequence) > random_index + 1:
                print(f"Index {random_index} is not a valid index for i+1 charge determination.")
                i_plus_1_charge = 0
            else:
                i_plus_1_charge = determine_charge(prot_sequence[random_index+1], random_index + 1, charged_indices)
            if random_index < 1:
                print(f"Index {random_index} is not a valid index for i-1 charge determination.")
                i_minus_1_charge = 0
            else:
                i_minus_1_charge = determine_charge(prot_sequence[random_index-1], random_index - 1, charged_indices)
            print(f"{Colors.BLUE} addPKAconstDec for residue index {random_index}: {addPKAconstDec}{Colors.RESET}")
            # print(f"i+2 charge: {i_plus_2_charge}")
            # print(f"i-2 charge: {i_minus_2_charge}")
            # Decision-making based on protonation change
            decision, totalEt, deltaE = protonation_decision(
                proposed_charges, charged_indices, pH=input_pH,
                proposed_electrostatic=proposed_electrostatic,
                proposed_shortrange=proposed_shortrange,
                proposed_contacts =proposed_dna_contacts,
                curr_electrostatic=curr_electrostatic,
                curr_shortrange=curr_shortrange,
                curr_contacts = curr_dna_contacts,
                residue_type=prot_sequence[random_index],
                temperature=temperature,
                i_minus_2_charge=i_minus_2_charge,
                i_plus_2_charge=i_plus_2_charge,
                salt=salt,
                addPKAconst=addPKAconstDec,
                i_minus_1_charge=i_minus_1_charge,
                i_plus_1_charge=i_plus_1_charge,
            )
            
            # Log the protonation decision (log step even if no change)
            log_entry = {
                'step': step,
                'random_index': random_index,
                'proposed_charges': proposed_charges,
                'current_charges': charged_indices,
                'decision': decision,
                'totalEt': totalEt,
                'deltaE': deltaE
            }
            protonation_log_data.append(log_entry)

            # If the protonation change is accepted, update the system charges
            if decision:
                # Protonation change accepted: update the main system and continue writing to the main DCD
                charged_indices = proposed_charges
                system = temp_system
                print(f"Protonation change accepted at step {step}. Continuing with new state.")

                system.reporters.append(dcd_reporter)

            else:
                print(f"Protonation change rejected at step {step}.")

            # except Exception as e:
            #     print(f"Error during simulation proposal at step {step}: {e}")
            #     print("Skipping protonation change and continuing with current state.")
                # Log the failed attempt without making changes
                # log_entry = {
                #     'step': step,
                #     'random_index': random_index,
                #     'proposed_charges': proposed_charges,
                #     'current_charges': charged_indices,
                #     'decision': False,
                #     'totalEt': None,
                #     'deltaE': None
                # }
                # protonation_log_data.append(log_entry)
            # finally:
            # Remove the proposed PDB file immediately


            # !!!!!!!!!!!!!!!!!!!!!
            if os.path.exists(ca_pdb_proposed):
                os.remove(ca_pdb_proposed)
            if os.path.exists(f'TOP{step}.pdb'):
                os.remove(f'TOP{step}.pdb')
            print(ca_pdb_proposed)
        # Update the charges log for each step
            current_charges = deepcopy(charges_data[-1])
            for idx in titratable_indices:
                current_charges[f"{idx+1}_{prot_sequence[idx]}"] = determine_charge(prot_sequence[idx], idx, charged_indices)
            current_charges['step'] = step
            charges_data.append(current_charges)

        # Save log data and charges to CSV files
        pd.DataFrame(protonation_log_data).to_csv(output_log_path, index=False)
        pd.DataFrame(charges_data[1:]).to_csv(output_charges_path, index=False)

    # state = system.context.getState(getPositions=True)
    # last_positions = state.getPositions()
    # print(last_positions)

    # pbc_Wrap(init_structure, output_trajectory,box_dims=[box_length, box_length, box_length,90,90,90])
    print(f"{Colors.GREEN}Simulation completed{Colors.RESET}")
    print("\n")
    print(f"{Colors.GREEN}Trajectory saved to {output_trajectory}{Colors.RESET}")

def main():
    # # Initialize parser
    parser = argparse.ArgumentParser(description="Coarse-grained state simulation.")
    parser.add_argument("--path_to_FA_protein",type=str,required=True,help="Path for the full-atom PDB file")
    parser.add_argument("--sequence", type=str,required=False,default="X",help="For IDP instead of PDB add the sequnce")
    parser.add_argument("--path_to_output_dcd",type=str,required=True,help="Path for the output DCD file")
    parser.add_argument("--structured_ranges", nargs="+", type=int, required=False, help="Indices of structured residues as input",default=[])
    parser.add_argument("--temperature",type=float, required=False, help="Input temperature value for simulation",default=300)
    parser.add_argument("--ionic_strength",type=float,required=False, help="Input total ionic strength for simulation",default=0.15)
    parser.add_argument("--sh_factor",type=float,required=False,help="Multipilier factor to increase/decrease the strength of short-range interactions",default=1.0)
    parser.add_argument("--steps_total",type=int,required=False,help="Total number of steps for simulation",default=200000000)
    parser.add_argument("--DNA_length",type=int,required=False,help="Length of DNA chain",default=0)
    parser.add_argument("--input_pH", type=float, required=False, help="Input pH value for simulation", default=7.4)
    parser.add_argument("--output_charges_path", type=str, required=False, help="Path to output charges CSV file")
    parser.add_argument("--output_log_path", type=str, required=False, help="Path to output log CSV file")
    parser.add_argument("--check_frequency", type=int, required=False, help="Frequency of checks during simulation")
    parser.add_argument("--charged_indices", nargs="+", type=int, required=False, help="Indices of His residues which will be initiated as charged, rather neutar. This does not mean they are necessarily fluctuable, and may be set fixed (for more details check --titriable indices flag)",default=[])
    parser.add_argument("--titriable_indices", nargs="+", type=int, required=False, help="Indices of residues which are allowed to fluctuate",default=[])
    parser.add_argument("--change_His_charge", type=str,required=False,help="Wether to allow His to fluctuate. Enter True if desired",default="False")
    parser.add_argument("--dna_specific", type=str, required=False,help="Add specific dna contacts or not", default="False")
    parser.add_argument("--His0ContactEpsilon",type=float,required=False,default=0,help="The value of contact of neutral His with DNA")
    # parser.add_argument("--HisPlusContactEpsilon",nargs="+",type=float,required=False,default=4.2,help="The value of contact of specific charged His with DNA")
    parser.add_argument(
    "--HisPlusContactEpsilon",
    nargs="+",
    type=float,
    default=[],
    help=(
        "Values corresponding one-to-one with "
        "--hisPlusEpsilonIndices. Other charged His use 4.2."
    ),
    )
    parser.add_argument("--hisPlusEpsilonIndices",nargs="+", type=int, required=False, help="Indices of His which will have modified contact strength",default=[])
    parser.add_argument("--epsilon_scale",type=float,required=False,default=1.0,help="Scaling factor for protein-DNA contact epsilon")
    parser.add_argument("--deviceIndex",type=str,required=False,default="0",help="OpenCL device index to use")
    parser.add_argument("--addPKAconst",type=float,required=False,default=0.0,help="shift the pKa of specific His by constant")
    parser.add_argument("--addPKAconstIndices",nargs="+", type=int, required=False, help="Indices of residues which will have shifted pKa",default=[])

    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    print("\n")
    print("~~~~~~~~~~~~~~~ Parameteres Provided for the simuation ~~~~~~~~~~~~~~~~","\n")
    # Parse the arguments
    args = parser.parse_args()
    structured_ranges = args.structured_ranges
    output_trajectory = args.path_to_output_dcd
    temperature = args.temperature
    ionic_strength = args.ionic_strength
    sh_factor = args.sh_factor
    steps_total = args.steps_total
    DNA_length = args.DNA_length
    check_frequency = args.check_frequency
    output_log_path = args.output_log_path
    output_charges_path = args.output_charges_path
    input_pH = args.input_pH    
    path_to_FA_protein = args.path_to_FA_protein
    input_titrable_indices = args.titriable_indices
    change_His_charge = args.change_His_charge.lower() == "true"
    charged_indices = args.charged_indices
    is_dna_specific = args.dna_specific.lower() == "true"
    his0contactEpsilon=args.His0ContactEpsilon
    hisPluscontactEpsilon=args.HisPlusContactEpsilon
    hisPlusEpsilonIndices=args.hisPlusEpsilonIndices
    epsilon_scale=args.epsilon_scale
    deviceIndex=args.deviceIndex
    addPKAconst=args.addPKAconst
    addPKAconstIndices=args.addPKAconstIndices
    sequence=args.sequence


    if len(structured_ranges)>0:
        #reorder to 2D arrays of ranges
        structured_ranges = [structured_ranges[i:i+2] for i in range(0, len(structured_ranges), 2)]

    # Define ANSI escape codes for colors
    class Colors:
        BLUE = "\033[94m"   # Label color
        GREEN = "\033[92m"  # Normal values
        RED = "\033[91m"    # None values
        RESET = "\033[0m"   # Reset color


    # Prepare data for aligned printing
    labels = [
        "Path to the full-atom protein provided:",
        "Path to the output DCD file provided:",
        "structured indices of the protein provided",
        "Temperature provided:",
        "Ionic strength provided:",
        "Short-range factor provided:",
        "Total number of steps provided:",
        "DNA length provided:",
        "Check frequency provided:",
        "Output log path provided:",
        "Output charges path provided:",
        "Input pH provided:",
        "Titrable indices provided:",
        "Charged His indices provided:",
        f"Added pKa constant of: for indices:  + {str(addPKAconstIndices)}"
    ]

    values = [
        path_to_FA_protein,
        output_trajectory,
        structured_ranges,
        temperature,
        ionic_strength,
        sh_factor,
        steps_total,
        DNA_length,
        check_frequency,
        output_log_path,
        output_charges_path,
        input_pH,
        input_titrable_indices,
        charged_indices,
        addPKAconst
    ]

    # Compute max label length for alignment
    max_label_length = max(len(label) for label in labels)

    # Print with color and alignment
    for label, value in zip(labels, values):
        color = Colors.RED if value is None else Colors.GREEN
        formatted_value = "None" if value is None else str(value)
        
        print(f"{Colors.BLUE}{label:<{max_label_length}} {color}{formatted_value:>10}{Colors.RESET}")

    if sequence!="X":
        print(f"{Colors.BLUE}Sequence provided for IDP simulation:{Colors.RESET} {Colors.GREEN}{sequence}{Colors.RESET}")

    if change_His_charge:
        print(f"{Colors.RED}His charge will be allowed to fluctuate{Colors.RESET}")
    else:
        print(f"{Colors.RED}His charge is fixed. Only {charged_indices} are charged.\nHis WILL NOT BE ALLOWED to fluctuate{Colors.RESET}")

    print("\n")
    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    print("\n")

    
    run_simulation(path_to_FA_protein,output_trajectory,temp=temperature,salt=ionic_strength,structured_ranges=structured_ranges,sh_factor=sh_factor,steps_total=steps_total,DNA_length=DNA_length,
                   check_frequency=check_frequency,output_log_path=output_log_path,output_charges_path=output_charges_path,input_pH=input_pH,input_titrable_indices=input_titrable_indices,change_His_flag=change_His_charge,charged_indices=charged_indices,is_dna_specific=is_dna_specific,his0contactEpsilon=his0contactEpsilon,hisPluscontactEpsilon=hisPluscontactEpsilon,
                   epsilon_scale=epsilon_scale,addPKAconst=addPKAconst,addPKAconstIndices=addPKAconstIndices,deviceIndex=deviceIndex,idp_sequence=sequence,hisPlusEpsilonIndices=hisPlusEpsilonIndices)

if __name__ == '__main__':
    main()

# example:
# for partially structured structure
'''
python run_DNA_struct_idr.py --path_to_FA_protein 'FOXA2DBD.pdb' --path_to_output_dcd '/trajectories/rivka/DNAopenmm/test.dcd' --temperature 300 --ionic_strength 0.1 --DNA_length 1 --input_pH 5.5 --output_charges_path '/trajectories/rivka/DNAopenmm/charges.csv' --output_log_path '/trajectories/rivka/DNAopenmm/log.log' --change_His_charge True --steps_total 20000 --check_frequency 1000 --sh_factor 1.1 --structured_ranges 0 83 --dna_specific False
'''
