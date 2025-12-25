#! /bin/bash
# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Add wrapper script directory to PATH so 'pocc' and 'iscc' commands are available
export PATH="$SCRIPT_DIR:$PATH"

# add ampl to PATH
export PATH="$(pwd)/ampl.linux-intel64/:$PATH"
chmod +x $(pwd)/ampl.linux-intel64/gurobi
chmod +x $(pwd)/ampl.linux-intel64/amplkey
chmod +x $(pwd)/ampl.linux-intel64/leasefingerprint

host=$(hostname)

if [[ "$host" == *stanford* ]]; then
    source /cad/xilinx/Vitis/2022.1/settings64.sh
elif [[ "$host" == *cmu* ]]; then
    source /afs/ece.cmu.edu/support/xilinx/xilinx.release/Vivado-2022.1/Vitis_HLS/2022.1/settings64.sh
else
    echo "Hostname is '$host' — does not contain 'stanford' or 'cmu'."
    read -p "Please pick your university (stanford/cmu): " choice
    case "$choice" in
        stanford|Stanford|STANFORD)
            source /cad/xilinx/Vitis/2022.1/settings64.sh
            ;;
        cmu|CMU|Cmu)
            source /afs/ece.cmu.edu/support/xilinx/xilinx.release/Vivado-2022.1/Vitis_HLS/2022.1/settings64.sh
            ;;
        *)
            echo "Invalid choice. Exiting."
            exit 1
            ;;
    esac
fi

conda activate prometheus