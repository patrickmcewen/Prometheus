#! /bin/bash
# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Add wrapper script directory to PATH so 'pocc' and 'iscc' commands are available
export PATH="$SCRIPT_DIR:$PATH"

# add ampl to PATH
export PATH="$(pwd)/ampl.linux-intel64/:$PATH"
chmod +x /nfs/pool0/pmcewen/rsgvm19dir/Prometheus/ampl.linux-intel64/gurobi

source /cad/xilinx/Vitis/2022.1/settings64.sh