#!/bin/bash
# The four CasADi CPU legs of Sec. 8.4 (MX and map, each interpreted and
# compiled), on the C3 block where the published Sec. 8.4 CPU rows ran (EPYC
# 9474F, node4405/4406/4409/4410; checked against the paper's compare_ad*.tex,
# 2026-12-18). Submit from the benchmark checkout root.
#
# NOT exclusive: on 2026-12-18 the CPU blocks carried ~2-day jobs, and
# Sungho chose to run now on one core with co-tenancy logged rather than wait.
# Every leg is pinned to the first allocated CPU (TASKSET), as in compare-ad.
# Results stay in data/results/; review them before `make save`.
# 2 CPUs / 10G: the nodes were memory-full; the largest leg peaked at 5.8 GB.
#SBATCH --job-name=exa-compare-casadi
#SBATCH --output=exa-compare-casadi-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -C "node4405|node4406|node4409|node4410"
#SBATCH --mem=10G
#SBATCH --time=08:00:00
#SBATCH --partition=mit_preemptable

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
[ -f Makefile ] || { echo "submit from the benchmark checkout root" >&2; exit 1; }

cotenancy() {
  local when="$1" n="${SLURMD_NODENAME:-$(hostname -s)}"
  local alloc other
  alloc=$(scontrol show node "$n" 2>/dev/null | grep -o "CPUAlloc=[0-9]*" | head -1) || true
  other=$(squeue -w "$n" -h -o "%i %u %C" 2>/dev/null | grep -v "^${SLURM_JOB_ID:-none} " | wc -l | tr -d " ") || true
  echo "co-tenancy[$when] node=$n ${alloc:-CPUAlloc=?} other_jobs=${other:-?} load=$(cut -d" " -f1-3 /proc/loadavg 2>/dev/null || echo "?")"
}
cotenancy start || true
trap 'cotenancy end || true' EXIT

export JULIA_DEPOT_PATH="$HOME/.julia-legs/${SLURM_JOB_NAME:-leg}:$HOME/.julia"
mkdir -p "$HOME/.julia-legs/${SLURM_JOB_NAME:-leg}"
export PATH="$HOME/.juliaup/bin:$PATH"
[ -x "$HOME/julia-1.12.0/bin/julia" ] && export JULIA="$HOME/julia-1.12.0/bin/julia"

timeout 45m make setup || { echo "make setup failed or timed out" >&2; exit 1; }
set +u
for _mi in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
  [ -f "$_mi" ] && . "$_mi" 2>/dev/null
done
set -u
module load gcc/14.3.0 miniforge/25.11.0-0 2>/dev/null || echo "note: module load failed" >&2
# Compute nodes here cannot reach PyPI (pip hung 1h45m on 2026-12-18), and
# these legs need only numpy + casadi. Build the venv on the login node first,
# from the lock pins:  python3.12 -m venv data/compare-venv &&
#   data/compare-venv/bin/pip install $(grep -iE '^(numpy|casadi)==' compare/requirements.lock)
# and fetch the cases there too:  make pglib
data/compare-venv/bin/python -c "import casadi, numpy; print('casadi', casadi.__version__, 'numpy', numpy.__version__)"
[ -d data/pglib-opf ] || { echo "run make pglib on the login node first" >&2; exit 1; }
(cd data && "${JULIA:-julia}" --project=.. ../compare/record_hw.jl CPU)
cotenancy lv || true
make compare-ad-casadi
cotenancy opf || true
make compare-ad-opf-casadi
