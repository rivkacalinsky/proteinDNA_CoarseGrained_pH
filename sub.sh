    
#!/bin/bash

# Variables
python_exec="python"
peptide='5E69c.pdb'
pH='12.0'
rep='2'
salt='0.100'
temp='300'
length='82'
shFactor='1.1'
sequence='X'
h0eps='0.0'
dna_length='1'
dna_specific='True'
steps_total='4000000'
check_frequency='1000'
device_index='0'
his_plus_epsilon_indices='13'
his_plus_contact_epsilon='18.8'
change_his_charge='True'
path_to_output_dcd="final_combined_trajectory_pH${pH}.dcd"
# Define log files
log_file="protonation_log_pH${pH}.csv"
charges_file="charges_pH${pH}.csv"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/staging"
conda_env="opencg-simulation"
# Create directories
mkdir -p ${OUT_DIR}

echo "#########################"
echo "Temp Directory is ${PWD}"

# Copy required files to scratch
cp "${SCRIPT_DIR}/run.py" "${OUT_DIR}/"
cp -R "${SCRIPT_DIR}/openCG" "${OUT_DIR}/"
cp "${SCRIPT_DIR}"/data/*.pdb "${OUT_DIR}/"
cd ${OUT_DIR}

eval "$(conda shell.bash hook)"
conda activate "${conda_env}"



# Run simulation
"${python_exec}" run.py --path_to_FA_protein "${peptide}" \
    --path_to_output_dcd "${path_to_output_dcd}" \
    --temperature "${temp}" \
    --ionic_strength "${salt}" \
    --DNA_length "${dna_length}" \
    --input_pH "${pH}" \
    --dna_specific "${dna_specific}" \
    --output_charges_path "${charges_file}" \
    --output_log_path "${log_file}" \
    --change_His_charge "${change_his_charge}" \
    --steps_total "${steps_total}" \
    --check_frequency "${check_frequency}" \
    --sh_factor "${shFactor}" \
    --deviceIndex "${device_index}" \
    --structured_ranges 0 "${length}" \
    --His0ContactEpsilon "${h0eps}" \
    --hisPlusEpsilonIndices "${his_plus_epsilon_indices}" \
    --HisPlusContactEpsilon "${his_plus_contact_epsilon}" \
    --sequence "${sequence}"
#SOX2
#1O4Xc: 28 62 66
#       3.65 0 0

#WTGR
#5E69: 13 34
#      2.92 0
#new 18.8

#SV40
#2ITLc: 74 72 126 19 58 39
#       4.31 0 0 0 0 0 
#new: 18.8

#PwTBP 48
#1AIS     9.47

#HPV16
#1R8P 35 104 116 124 5 23 39 43 86 120
#    0.47 0.3 1.21 0.31 0 0 0 0 0 0
#new 1.4 0.63 1.65 0.63
