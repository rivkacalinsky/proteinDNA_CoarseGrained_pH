import numpy as np
import pandas as pd
import os
import warnings
import MDAnalysis as mda
import MDAnalysis.transformations as trsfrm 
from MDAnalysis.lib.nsgrid import FastNS
from MDAnalysis.lib.distances import distance_array
from scipy.spatial.transform import Rotation as R
import openCG.utils.helper_functions as helper_functions

__author__ = 'Andrew Latham'

__modified_by__ = 'Shuming Liu'
__modified_again_by__ = 'Ilan Edelstein'


"""
A python script for inserting molecules, similar to gmx insert-molecules. 
"""
def insert_molecules_fixed(new_pdb, output_pdb, existing_pdb=None, zShift=[0,0,0], write_TER=False):
    """
    Insert a molecule into an existing PDB file at its original coordinates with a Z-shift.

    Parameters
    ----------
    new_pdb : str
        Path of the new PDB file to be inserted (e.g., polyP).
    
    output_pdb : str
        Path of the output combined PDB file.
    
    existing_pdb : str or None
        Path of an existing PDB file (e.g., protein PDB). If None, only the new PDB is saved.
    
    zShift : float
        Fixed shift applied to the z-coordinates of the new molecule (in angstroms).
    
    write_TER : bool
        Whether to write 'TER' records in the final PDB.
    """

    # Load existing PDB (protein) if provided
    if existing_pdb is not None:
        atoms = helper_functions.parse_pdb(existing_pdb)
    else:
        atoms = pd.DataFrame()

    # Load new molecule (polyP) PDB
    new_atoms = helper_functions.parse_pdb(new_pdb)

    # Apply Z-shift to polyP
    
    new_atoms['x'] += zShift[0]
    new_atoms['y'] += zShift[1] 
    new_atoms['z'] += zShift[2]
    # Combine both molecules
    atoms = pd.concat([atoms, new_atoms], ignore_index=True)

    # Reset serial numbers if needed
    atoms['serial'] = list(range(len(atoms.index)))

    # Write final PDB
    helper_functions.write_pdb(atoms, output_pdb, write_TER=write_TER)

    print(f"Inserted {new_pdb} into {existing_pdb} with a Z-shift of {zShift} Å. Output saved to {output_pdb}.")


def insert_molecules(new_pdb, output_pdb, n_mol=1, radius=0.5, existing_pdb=None, max_n_attempts=10000, 
                     box=[100, 100, 100], method='FastNS', reset_serial=True, write_TER=False, center=False, d=0,zShift=0):
    """
    Insert multiple copies of given molecule into an existing pdb or a new empty box. 
    Note all the length parameter units are nm, though coordinates in pdb are in unit angstroms. 
    Currently this function only supports using orthogonal box. 
    
    Parameters
    ----------
    new_pdb : str
        Path of the new pdb file to be inserted. 
    
    output_pdb : str
        Path of the output pdb file. 
    
    n_mol : int
        Number of copies of the new molecule to be inserted. 
    
    radius : float or int
        Radius for each atom in unit nm. Insertion ensures the distance between any two atoms are larger than 2*radius under periodic boundary condition. 
    
    existing_pdb : None or str
        Path of an existing pdb file. If None, the molecules will be inserted into a new empty box, otherwise, inserted into a copy of existing_pdb. 
    
    max_n_attempts : int
        Maximal number of attempts to insert. Ensure this value no smaller than n_mol. 
    
    box : list or numpy array, shape = (3,)
        New box size in unit nm. 
    
    method : str
        Which method to use for detecting if the inserted molecule has contact with existing atoms. 
        This parameter can be 'FastNS' or 'distance_array'. 
        FastNS should be faster than distance_array, especially for large systems. 
    
    reset_serial : bool
        Whether to reset serial to 0, 1, ..., N - 1. 
        If True, the serial in the final pdb is reset as 0, 1, ..., N - 1. 
        If False, the serial remains unchanged. 
        If True and atom number > 1,000,000, the serial remains unchanged since the largest atom serial number allowed in pdb is 999,999. 
    
    """
    assert method in ['FastNS', 'distance_array'] # check method
    assert max_n_attempts >= n_mol
    print(f'Check contact with {method} method. ')
    if existing_pdb is None:
        atoms = pd.DataFrame()
    else:
        atoms = helper_functions.parse_pdb(existing_pdb)
    new_atoms = helper_functions.parse_pdb(new_pdb)
    new_coord=new_atoms[['x', 'y', 'z']].to_numpy()
    # new_coord[:, 2] += zShift
    
    new_coord -= np.mean(new_coord, axis=0)
    count_n_mol = 0
    count_n_attempts = 0
    cutoff = float(2*10*radius) # convert nm to angstrom
    box_a, box_b, box_c = 10*(box[0]-d), 10*(box[1]-d), 10*(box[2]-d) # convert nm to angstrom
    dim = np.array([box_a, box_b, box_c, 90.0, 90.0, 90.0])
    if method == 'FastNS':
        dim = dim.astype(np.float32)
        if len(atoms.index) > 0:
            coord = atoms[['x', 'y', 'z']].to_numpy().astype(np.float32)
            grid_search = FastNS(cutoff, coord, dim, pbc=True)
    while (count_n_mol < n_mol) and (count_n_attempts < max_n_attempts):
        # get a random rotation
        rotate = R.random()
        new_coord_i = rotate.apply(new_coord)
        # get a random translation
        translate = np.random.uniform(0, 1, 3)*np.array([box_a, box_b, box_c])
        # translate[2] += zShift
        translate[2] += zShift
        translate[1] += zShift
        new_coord_i += translate
        if len(atoms.index) == 0:
            new_atoms_i = new_atoms.copy()
            new_atoms_i[['x', 'y', 'z']] = new_coord_i
            # new_atoms_i[::2] += zShift
            atoms = pd.concat([atoms, new_atoms_i], ignore_index=True)
            count_n_mol += 1
            if method == 'FastNS':
                coord = atoms[['x', 'y', 'z']].to_numpy().astype(np.float32)
                grid_search = FastNS(cutoff, coord, dim, pbc=True)
        else:
            flag = False
            if method == 'distance_array':
                coord = atoms[['x', 'y', 'z']].to_numpy()
                d = distance_array(coord, new_coord_i, dim)
                if np.amin(d) >= cutoff:
                    flag = True
            elif method == 'FastNS':
                results = grid_search.search(new_coord_i.astype(np.float32))
                if len(results.get_pair_distances()) == 0:
                    flag = True
            if flag:
                new_atoms_i = new_atoms.copy()
                new_atoms_i[['x', 'y', 'z']] = new_coord_i
                # new_atoms_i[::2] += zShift
                atoms = pd.concat([atoms, new_atoms_i], ignore_index=True)
                count_n_mol += 1
                if method == 'FastNS':
                    coord = atoms[['x', 'y', 'z']].to_numpy().astype(np.float32)
                    grid_search = FastNS(cutoff, coord, dim, pbc=True)
        count_n_attempts += 1
    
    # determine if the number of molecules were successfully added:
    if count_n_mol == n_mol:
        print(f'Successfully inserted {n_mol} molecules.')
    else:
        print(f'Could not successfully insert {n_mol} molecules in {count_n_attempts} attempts.')
        print(f'Only added {count_n_mol} molecules. Try increasing the box size or number of attempts to add more molecules.')
    if reset_serial:
        n_atoms = len(atoms.index)
        if n_atoms > 1000000:
            print(f'Too many atoms. Cannot reset serial as 0, 1, ..., N - 1. Serial remains unchanged.')
        else:
            atoms['serial'] = list(range(len(atoms.index)))
    # write the final pdb
    helper_functions.write_pdb(atoms, output_pdb, write_TER=write_TER)
    if center:
        print(f'in a cubic box of length {box[0]} nm and volume {box[0]**3} nm^3')
        warnings.filterwarnings("ignore", message="Found no information for attr: 'formalcharges'")
        u = mda.Universe(output_pdb)
        t1 = trsfrm.set_dimensions(np.array([box[0]*10, box[1]*10, box[2]*10, 90.0, 90.0, 90.0]))
        t3 = trsfrm.center_in_box(u.atoms, center='mass')
        transformations = [t1, t3] 
        u.trajectory.add_transformations(*transformations)
        with mda.Writer(output_pdb , u.atoms.n_atoms) as writer:
            writer.write(u.atoms)
        # helper_functions.fix_pdb_after_centering(output_pdb, 'mtmp.pdb')
        pdb = helper_functions.parse_pdb(output_pdb)
        helper_functions.write_pdb(pdb, output_pdb, write_TER=True)
        with open(output_pdb, 'r') as infile:
            lines = infile.readlines()
        with open(output_pdb, 'w') as outfile:
            outfile.write(f'CRYST1  {float(box[0]*10):.3f}  {float(box[1]*10):.3f}  {float(box[2]*10):.3f}  90.00  90.00  90.00 P 1           1\n')
            for line in lines:
                    outfile.write(line)




