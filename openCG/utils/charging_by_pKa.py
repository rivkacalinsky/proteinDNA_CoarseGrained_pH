from typing import List
import numpy as np
import openmm as mm
from openmm import unit
import openmm.app as app
from openCG.lib import NA, kB, EC, VEP, _amino_acids, _dna_nucleotides
import math

""" 
This module contains functions to determine the charge of a residue and update it based on the pKa values of its titratable groups.
"""

def determine_charge(res_symbol: str, res_index: int, charged_indices: List[int]) -> int:
    """
    Determine the charge of a residue based on its symbol and index.
    If the residue is not in the charged_indices list, the native charge is returned. Otherwise, the charge is modified.
    """
    native_charges = {
        'H': 0,
        'D': -1,
        'E': -1,
        'K': 1,
        'R': 1,
        'Y': 0
    }

    alternative_charges = {
        'H': 1,
        'D': 0,
        'E': 0,
        'K': 0,
        'R': 0,
        'Y': -1
    }

    charge: int
    if not res_index in charged_indices:
        charge = native_charges.get(res_symbol,0)
    else:
        # charge is modified
        charge = alternative_charges.get(res_symbol,0)

    if charge is None:
        raise ValueError(f'Input residue {res_index}_{res_symbol} cannot be altered during simulation')
    return charge


def validate_titratable_indices(sequence: str, charged_indices: List[int]):
    """
    Validate that the charged indices are titratable residues (H, D, E, K, R, Y) in the sequence
    """
    titriable_indices = [i + 1 for i, res in enumerate(sequence) if res in ['H']]
    for charged_idx in charged_indices:
        if charged_idx not in titriable_indices:
            raise ValueError(f'Selected index {charged_idx} is not a titratable residue (H, D, E, K, R, Y)')
        

def update_residue_charges(updated_lines, charged_indices, coordinates,ca_pdb_filepath,new_pdb_path=None):
    """
    Update the charges of the residues in the PDB file based on the charged_indices list.
    """
    # Mapping for residue states based on whether they are charged or neutral
    residue_states = {
        'HIS': ('HIE', 'HIP'), 'ASP': ('ASP', 'ASH'), 'GLU': ('GLU', 'GLH'),
        'ARG': ('ARG', 'ARN'), 'LYS': ('LYS', 'LYN'), 'TYR': ('TYR', 'TYM'), 'HIE': ('HIE', 'HIP'),'HIP': ('HIE', 'HIP')
    }
    with open(ca_pdb_filepath, 'r') as inpStruc:
        for line in inpStruc:
            if 'END' in line:
                break
            if 'ATOM' in line:
                # print(line[7:11])
                # res_idx = int(line[7:11])
                res_name = line[17:20]
                # print(line[23:26])
                res_idx = int(line[23:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coordinates.append([x, y, z])
                if res_name in residue_states:
                    neutral_form, charged_form = residue_states[res_name]
                    updated_line = line.replace(res_name, charged_form if res_idx-1 in charged_indices else neutral_form)
                    # updated_line = line.replace(res_name, 'ASP' if res_name in ['HIS','HIP','HIE'] else res_name)
                else:
                    updated_line = line
            else:
                updated_line = line
            updated_lines.append(updated_line)
    
    if new_pdb_path is None:
        with open(ca_pdb_filepath, 'w') as upStruc:
            upStruc.writelines(updated_lines)
        print(f'Charges updated in the PDB file: {ca_pdb_filepath}')
    else:
        with open(new_pdb_path, 'w') as upStruc:
            upStruc.writelines(updated_lines)
    print(f'Charges updated in the PDB file: {new_pdb_path}')


def dh_energy_calc(r,q=1, cutoff=5*unit.nanometer,ionic_conc=0.15):
    # r = R.value_in_unit(unit.nanometer)
    dielectric_water=80.0
    temp=300
     #*unit.molar
    ar=0.14
    alpha = NA*EC**2/(4*np.pi*VEP)
    Kcoul = alpha.value_in_unit(unit.kilojoule_per_mole*unit.nanometer)
    cutoff_value = cutoff.value_in_unit(unit.nanometer)
    kappa_squarred = ((dielectric_water)*(VEP)*(kB)*(temp)) / ((2)*((EC)**2)*(ionic_conc)*(1000)*(NA))
    kappa = np.sqrt(kappa_squarred.value_in_unit(unit.mole*unit.joule*unit.farad/(unit.meter*unit.kelvin*unit.coulomb**2))) * 1e9 #convert to nm
    Bk    = np.exp(kappa*ar)/(1+(kappa*ar))
    
    offset=math.exp(-cutoff_value/kappa)/(dielectric_water*cutoff_value)
    offseted_potential = q*q*Kcoul*Bk*(((math.exp(-r/kappa)/(dielectric_water*r))-offset))

    return offseted_potential*unit.kilojoule_per_mole

def protonation_decision(proposed_charges, charged_indices, pH, proposed_electrostatic, proposed_shortrange,proposed_contacts, curr_electrostatic, curr_shortrange, curr_contacts, residue_type,temperature=310,i_minus_2_charge=0,i_plus_2_charge=0,salt=0.15,addPKAconst=0,addPKAconstIndices=[],i_minus_1_charge=0,i_plus_1_charge=0):
    """
    Decide whether to accept or reject a proposed protonation state change based on the energy difference between the current and proposed states.
    i_minus_2_charge and i_plus_2_charge are the charges of the residues two positions away from the titratable residue.
    """
    # Reference pKa values for titratable residues
    # https://onlinelibrary.wiley.com/doi/10.1110/ps.051840806
    pKa_ref_values = {
        'H': 6.3,  #6.3  # Histidine
        'D': 3.9,  # Aspartic acid
        'E': 4.25,  # Glutamic acid
        'K': 10.4, # Lysine
        'R': 12.0, # Arginine
        'Y': 9.84,  # Tyrosine
        'C': 8.55
    }

    # Constants
    if isinstance(temperature, unit.Quantity):
        T_kelvin = temperature.value_in_unit(unit.kelvin)
    else:
        T_kelvin = float(temperature)

    Kboltzamn = 2.479 * (T_kelvin / 298.0) * unit.kilojoule_per_mole
    kBTln10 = Kboltzamn * np.log(10)
    deltaElectrostatic = proposed_electrostatic - curr_electrostatic
    deltaContacts = proposed_contacts - curr_contacts
    deltaLj = proposed_shortrange - curr_shortrange
    deltaE = deltaElectrostatic + deltaLj + deltaContacts
    
    # print('deltaE', deltaE)

    # Get the reference pKa and the charge sign for the residue type
    pKaBase = pKa_ref_values.get(residue_type, None)
    if pKaBase is None:
        raise ValueError(f"residue {residue_type} cannot be changed")

    pKaRef = pKaBase + addPKAconst
    print('pKaRef after const check', pKaRef)
    # Apply the approximation for pH vs pKa (Skip this for Histidine)

    is_added_to_flipped_state = len(proposed_charges) > len(charged_indices)

    if residue_type in ["H", "D", "E"]:
        # H:   0  -> +1 when added
        # D/E: -1 ->  0 when added
        delta_q = +1 if is_added_to_flipped_state else -1

    elif residue_type in ["K", "R", "Y", "C"]:
        # K/R: +1 -> 0 when added
        delta_q = -1 if is_added_to_flipped_state else +1

    else:
        raise ValueError(f"residue {residue_type} cannot be changed")
    # according to the i+2 neighbors charge, and the current process (protonation or deprotonation), a constant energy contribution is added to the total energy
    # currently to estimate the contribution, debye huckle is used for a distance of 0.7 nm
    cutoff = 5*unit.nanometer
    if salt > 0.1:
        cutoff=3.5*unit.nanometer
    dh_energy = dh_energy_calc(1.0, q=1,ionic_conc=salt, cutoff=cutoff)
    # print('deltaE before constant',deltaE)
    dh_energyiP1 = dh_energy_calc(0.8, q=1,ionic_conc=salt, cutoff=cutoff)

    for q_neighbor in [i_plus_2_charge, i_minus_2_charge]:
        deltaE += q_neighbor * delta_q * dh_energy

    for q_neighbor in [i_plus_1_charge, i_minus_1_charge]:
        deltaE += q_neighbor * delta_q * dh_energyiP1

    # print('deltaE after constant',deltaE)
    # Calculate transition energy according to equation 6 from the paper
    transEner = (delta_q  * kBTln10 * (pH - pKaRef))  #* unit.kilojoule_per_mole
    totalEt = deltaE + transEner
    # print('totalEt',totalEt)
    # Calculate probability fraction and threshold for the Monte Carlo decision
    fraction = float(totalEt / (Kboltzamn))
    threshold = np.exp(-fraction)

    if totalEt <= 0 * unit.kilojoule_per_mole:
        return True, totalEt, deltaE

    fraction = float(totalEt / Kboltzamn)
    threshold = np.exp(-fraction)

    if np.random.rand() < threshold:
        return True, totalEt, deltaE

    return False, totalEt, deltaE


def init_mm_framework(simulation, topology, coordinates, temperature, friction_coeff, timestep, minimizeEner=False, deviceidx=0):
    integrator = mm.LangevinMiddleIntegrator(temperature, friction_coeff, timestep)
    # platform = mm.Platform.getPlatformByName("CPU")
    platform = mm.Platform.getPlatformByName("OpenCL")
    # platform.setPropertyDefaultValue("Precision", "mixed")  # or "double" for full double precision
    # platform.setPropertyDefaultValue("DisablePmeStream", "true")
    system = app.Simulation(topology, simulation.system, integrator, platform, {'Precision': 'mixed','DeviceIndex': str(deviceidx)})
    # system = app.Simulation(topology, simulation.system, integrator, platform)
    system.context.setPositions(coordinates)
    if minimizeEner:
        system.minimizeEnergy()  # Minimization at initialization
    return system

