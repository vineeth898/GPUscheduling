# cuda-blocksize-tuner

Can thread-block sizes for **concurrently running CUDA kernels** be chosen automatically
instead of hand-tuned? This repo holds the experiment: 4 kernels, 6 pairs run on two CUDA
streams, a 4x4 block-size sweep, baselines, and a learned selector.
See `paper/literature_review.md` for related work and the gap this targets.

## Layout

| Path | Purpose |
|---|---|
| `src/kernels.cu`, `kernels.cuh` | vecadd, reduce, matmul (naive), conv (5x5, constant-mem filter); all 1D blocks |
| `src/main.cu` | `sweep` harness: solo timings, kernel features, concurrent + serial pair timings, `--verify` |
| `analysis/baselines.py` | default 256/256, per-kernel occupancy API, exhaustive optimum |
| `analysis/selector.py` | decision tree / random forest, leave-one-pair/kernel-out evaluation |
| `data/` | CSV output of the sweep |
| `src/sched.cu` | `sched` thread-budget scheduler experiment (main result of the paper) |
| `analysis/paper_analysis.py`, `extra_numbers.py` | paper tables, figures, statistics |
| `paper/` | literature review, `main.tex` (IEEE draft), `refs.bib` |

## Build (Windows)

Needs the CUDA Toolkit 12.x and Visual Studio 2022 Build Tools (C++ workload).
Open an "x64 Native Tools Command Prompt for VS 2022", then:

```
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

Or directly: `nvcc -O3 -std=c++17 -arch=sm_86 src/main.cu src/kernels.cu -o build/sweep.exe`

## Run

```
build\Release\sweep.exe --verify           # kernels vs CPU reference; must print PASS everywhere
build\Release\sweep.exe --reps 20          # full sweep -> data\features.csv, solo.csv, pairs.csv
pip install -r analysis/requirements.txt
python analysis/baselines.py
python analysis/selector.py --holdout pair
```

Quick trial: `--levels 0 --reps 5`.

## Output columns

- `pairs.csv`: `concurrent_ms` is the makespan of both kernels on separate streams;
  `serial_ms` runs them back-to-back on one stream; `speedup = serial/concurrent`.
  A speedup near 1.0 means the kernels did not really overlap.
- `regret` (computed in analysis) = `concurrent_ms` / best `concurrent_ms` in the group (1.0 = optimal).

## Scheduler experiment (`sched.exe`): thread budget

The GPU holds a fixed number of resident threads: 16 SMs x 1536 = 24,576 on the RTX 3050,
lower at block 64 where the 16-blocks-per-SM limit binds (16 x 16 x 64 = 16,384). The capacity
is computed per block size from the occupancy API.

14 jobs arrive at random times. Each asks for a fixed thread count
(768, 1536, 3072, 6144, 12288, 18432, 21504; two samples each) and runs its kernel as a
grid-stride loop with exactly that many threads. Kernels cycle through vecadd / reduce / matmul /
conv, and each job's data size (8-128 MiB) is assigned by a fixed shuffle, so work is not tied to
thread count. All job buffers are preallocated; memory is not the constraint. Work is issued in
slices so round robin can preempt and no kernel trips the Windows 2 s watchdog.

| Strategy | Rule |
|---|---|
| `sequential` | one job at a time, FCFS (baseline) |
| `fcfs` | arrival order; admit until the next job would overflow the thread budget, then wait (no skipping) |
| `sjf` | fewest threads first, admit while they fit |
| `ljf` | most threads first, then the next largest that still fits (backfill) |
| `round_robin` | preemptive: a gang of queued jobs that fits the budget runs one 5 ms quantum, then goes to the back |
| `unlimited` | no admission control: launch everything, oversubscribing the GPU |
| `moldable_fcfs` | FCFS, but a job that does not fit starts with whatever threads are free |
| `elastic_equal` | grids are resized every slice: capacity split equally among running jobs |
| `elastic_work` | capacity split in proportion to each job's remaining (solo-time) work |
| `elastic_srpt` | shortest estimated remaining time gets up to half the capacity, then the next, ... |
| `elastic_surplus` | each job keeps its request; leftover capacity is shared on top (ablation) |
| `sjf_time` | rigid, shortest estimated solo time first, backfill (same runtime info as the elastic allocators) |

Metrics per job: wait, turnaround, slowdown (turnaround / solo time). Per strategy: makespan,
means and maxima, thread utilization (time-averaged admitted threads / capacity) and peak admitted threads.

```
.\build.ps1                                   # builds sweep.exe and sched.exe
.\build\sched.exe --block 256 --seed 1 --check --outdir data/try1
.\run_experiments.ps1 -Root data/exp3         # full campaign E1 (load) / E2 (block) / E3 (proportional mix)
python analysis/paper_analysis.py --root data/exp3   # tables, figures, stats -> paper/
python analysis/extra_numbers.py  --root data/exp3   # E2/E3 paired stats, robustness (regret)
```

Headline (E1, n=32, vs the best fixed policy, including runtime-ordered `sjf_time`): elastic allocation cuts makespan ~27-30% and mean
turnaround up to ~57% (`elastic_srpt`), raising thread utilization from ~0.4 to ~0.89. `elastic_srpt`
stays within 0.3% of the best strategy in every one of the 8 tested conditions.

The earlier memory-budget version is kept in `src/legacy/sched_memory.cu`.

## Known limitations / to-do

- Verified on RTX 3050 Laptop / CUDA 12.0 / VS 2022 (MSVC 14.39): builds, `--verify` passes.
  nvcc prints harmless `#20014-D` warnings from the CUDA 12.0 header.
- **Overlap is weak at current sizes** (trial run, 5 reps): speedup (serial/concurrent) is ~0.65-0.97
  at level 0 (launch/event overhead dominates ~20 us kernels) and ~0.96-1.13 at level 2 (each kernel
  saturates the 16-SM GPU). Before collecting the real dataset, pick sizes/grids that leave SM room.
- Kernel A is always launched before B; launch order can bias results. Consider swapping.
- Both kernels in a pair use the same size level. Mixed sizes are a straightforward extension.
- Confirm real overlap in Nsight Systems for a few pairs; choose sizes that leave room to overlap
  (the 4 GB RTX 3050 limits the large sizes).
- The occupancy-API baseline is snapped to the nearest swept block size.
- Reduction needs power-of-two block sizes.
- Energy/power measurement (NVML) is not included yet.

## Building the paper

`paper/main.tex` uses the official IEEE Access LaTeX template. Its class, style, logo and font files are
not included in this repository: download the template from IEEE and copy `ieeeaccess.cls`,
`IEEEtran.cls`, `IEEEtran.bst`, `spotcolor.sty`, the `t1*` font files and the `*.png` logo files into
`paper/`. Then run `pdflatex main`, `bibtex main`, and `pdflatex main` twice. `main_ieeetran.tex` is an
earlier draft that builds with the standard `IEEEtran` class.

## Caveats on the headline numbers

- One laptop GPU and a synthetic 14-job workload.
- After Holm correction over eight seed-level comparisons, the signed-rank test is not below 0.05 (adjusted p = 0.0625 at best).
- Slicing overhead is larger at small thread counts (`analysis/overhead.py`), which favours the elastic policies;
  an equal-duration-slice rerun has not been done, so part of the measured gain may come from this.
