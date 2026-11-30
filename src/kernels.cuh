#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

// Static properties of a kernel, queried from the CUDA runtime.
struct KernelInfo {
  int regs;                 // registers per thread
  int static_smem;          // static shared memory per block (bytes)
  int dyn_smem_per_thread;  // dynamic shared memory per thread (bytes)
  int occ_block;            // block size suggested by cudaOccupancyMaxPotentialBlockSize
};

// One kernel plus its input/output buffers at a given problem-size level.
// All kernels use 1D blocks so "block size" is simply threads per block.
class Workload {
 public:
  virtual ~Workload() = default;
  virtual std::string name() const = 0;
  virtual std::string sizeDesc() const = 0;
  // Enqueue the kernel on `s` with `block` threads per block (async).
  virtual void launch(cudaStream_t s, int block) = 0;
  // Compare the last completed launch against a CPU reference.
  virtual bool verify() = 0;
  virtual double flops() const = 0;
  virtual double bytes() const = 0;  // ideal (compulsory) DRAM traffic
  virtual KernelInfo info() = 0;
  virtual int maxBlocksPerSM(int block) = 0;  // occupancy at this block size
};

// level in {0,1,2}: small / medium / large problem.
std::unique_ptr<Workload> make_workload(const std::string& name, int level);
const std::vector<std::string>& workload_names();
