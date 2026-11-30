// GPU job scheduling with a THREAD budget.
//
// The GPU can hold a fixed number of resident threads (SMs x threads/SM, further limited by
// blocks/SM at small block sizes). Each job asks for a fixed number of threads and runs its
// kernel as a grid-stride loop with exactly that many threads, so its thread footprint does not
// depend on its data size. The scheduler admits jobs only while the sum of admitted threads
// stays within the budget.
//
// Strategies:
//   sequential   one job at a time (FCFS), baseline
//   fcfs         arrival order; admit until the next job would overflow, then wait (no skipping)
//   sjf          fewest threads first; admit while they fit
//   ljf          most threads first; then the next largest that still fits (backfill)
//   round_robin  preemptive: a gang of jobs that fits the budget runs for one quantum,
//                then goes to the back of the queue. The whole gang is drained (synchronised) after each
//                quantum, so the effective quantum is >= the --quantum-ms setting (5 ms default).
//   unlimited    no admission control: launch every arrived job, oversubscribing the GPU
//   moldable_fcfs  FCFS; a job that does not fit starts anyway with the free threads (>= max(block, req/8)),
//                  allocation fixed once started
//   elastic_equal  all arrived jobs run; capacity split equally, recomputed on every arrival/finish
//   elastic_work   capacity split proportionally to estimated remaining solo time
//   elastic_srpt   shortest estimated remaining time gets up to capacity/2 threads, then the next, ...
//   elastic_surplus  every job keeps its requested threads (scaled down proportionally only if the sum exceeds
//                  capacity); idle surplus is shared in proportion to estimated remaining time
//   sjf_time     fixed-request (non-elastic) like sjf, but ordered by estimated remaining solo time
//                (solo_s x remaining fraction, the same estimate the elastic allocators use); admits any
//                queued job that fits the free budget (backfill). Gives the fixed-request baseline the
//                same runtime information as the elastic policies.
// Elastic strategies change a job's grid between slices (grid-stride kernels stay correct); a per-pass item
// cursor tracks progress so every item is processed exactly once per pass whatever the grid was.
//
// Work is issued as slices so round robin can preempt between slices and no kernel trips the
// Windows 2 s watchdog.
//
//   sched [--threads 768,1536,3072,6144,12288,18432,21504] [--data-mb 8,16,32,48,64,96,128]
//         [--samples 2] [--seed 1] [--block 256[,64,...]] [--capacity N]
//         [--arrival-frac 0.25] [--quantum-ms 5] [--iters-scale 1]
//         [--strategies sequential,fcfs,sjf,ljf,round_robin,unlimited,moldable_fcfs,elastic_equal,elastic_work,elastic_srpt,elastic_surplus,sjf_time]
//         [--outdir data/tsched] [--check]
//
// Slicing-overhead mode (solo runs only, no scheduling; the default behaviour above is unaffected):
//   sched --overhead out.csv [--reps 10] [--slice-mults 0.25,0.5,1,2,4,8,16] [--overhead-mb 8,48]
//         [--max-slice-ms 500] [--threads ...] [--block 256] [--seed 1]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common.cuh"

namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1ull << 20;

double since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Grid-stride kernels: process items [off, off+cnt) with whatever grid was launched.
// ---------------------------------------------------------------------------
__global__ void g_vecadd(const float* a, const float* b, float* c, size_t off, size_t cnt) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < cnt; t += stride)
    c[off + t] = a[off + t] + b[off + t];
}

__global__ void g_reduce(const float* in, float* out, size_t off, size_t cnt) {
  extern __shared__ float sh[];
  float s = 0.f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < cnt; t += stride)
    s += in[off + t];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (unsigned o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

__global__ void g_matmul(const float* A, const float* B, float* C, int N, size_t off, size_t cnt) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < cnt; t += stride) {
    size_t idx = off + t;
    int r = (int)(idx / N), c = (int)(idx % N);
    float acc = 0.f;
    for (int k = 0; k < N; ++k) acc += A[(size_t)r * N + k] * B[(size_t)k * N + c];
    C[idx] = acc;
  }
}

__global__ void g_init(float* p, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < n; t += stride)
    p[t] = (float)((t * 7u + 3u) % 13u) * 0.25f + 0.25f;  // deterministic, never zero
}

__constant__ float c_filt[25];

__global__ void g_conv(const float* in, float* out, int W, size_t off, size_t cnt) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < cnt; t += stride) {
    size_t idx = off + t;
    int x = (int)(idx % W), y = (int)(idx / W);
    float acc = 0.f;
    for (int dy = -2; dy <= 2; ++dy) {
      int yy = min(max(y + dy, 0), W - 1);
      for (int dx = -2; dx <= 2; ++dx) {
        int xx = min(max(x + dx, 0), W - 1);
        acc += in[(size_t)yy * W + xx] * c_filt[(dy + 2) * 5 + (dx + 2)];
      }
    }
    out[idx] = acc;
  }
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------
enum Kind { VECADD = 0, REDUCE = 1, MATMUL = 2, CONV = 3 };
const char* kKindName[] = {"vecadd", "reduce", "matmul", "conv"};
const int kBaseIters[] = {500, 400, 1, 200};
const int kItemsPerThread[] = {256, 256, 1, 32};  // items per thread per slice

struct Job {
  // fixed for the whole run
  int id = 0;
  Kind kind = VECADD;
  int threads_req = 0;
  int data_mb = 0;
  double arrival = 0;
  size_t items = 0, arr_bytes = 0, alloc_bytes = 0;
  int dim = 0, iters = 1;
  char* base = nullptr;  // preallocated device memory
  // depends on block size
  int block = 0, blocks = 0, threads = 0;
  size_t chunk = 0, spi = 0, total = 0;
  double solo_s = 0, slice_s = 0;
};

void size_job(Job& j, double iters_scale) {
  size_t bytes = (size_t)j.data_mb * MiB;
  switch (j.kind) {
    case VECADD: {
      size_t n = (bytes / 12) / 64 * 64;
      j.items = n; j.arr_bytes = n * 4; j.alloc_bytes = 3 * j.arr_bytes;
      break;
    }
    case REDUCE: {
      size_t n = ((bytes - 256) / 4) / 64 * 64;
      j.items = n; j.arr_bytes = n * 4; j.alloc_bytes = n * 4 + 256;
      break;
    }
    case MATMUL: {
      int N = (int)std::sqrt((double)bytes / 12.0) / 8 * 8;
      j.dim = N; j.items = (size_t)N * N; j.arr_bytes = j.items * 4; j.alloc_bytes = 3 * j.arr_bytes;
      break;
    }
    case CONV: {
      int W = (int)std::sqrt((double)bytes / 8.0) / 8 * 8;
      j.dim = W; j.items = (size_t)W * W; j.arr_bytes = j.items * 4; j.alloc_bytes = 2 * j.arr_bytes;
      break;
    }
  }
  j.iters = std::max(1, (int)std::llround(kBaseIters[j.kind] * iters_scale));
}

void configure(Job& j, int block) {
  j.block = block;
  j.blocks = (j.threads_req + block - 1) / block;
  j.threads = j.blocks * block;
  j.chunk = std::min(j.items, (size_t)j.threads * kItemsPerThread[j.kind]);
  j.spi = (j.items + j.chunk - 1) / j.chunk;
  j.total = (size_t)j.iters * j.spi;
}

float* ptr(const Job& j, int i) { return (float*)(j.base + (size_t)i * j.arr_bytes); }

void launch_dyn(const Job& j, cudaStream_t s, int blocks, size_t off, size_t cnt) {
  switch (j.kind) {
    case VECADD: g_vecadd<<<blocks, j.block, 0, s>>>(ptr(j, 0), ptr(j, 1), ptr(j, 2), off, cnt); break;
    case REDUCE: g_reduce<<<blocks, j.block, j.block * sizeof(float), s>>>(ptr(j, 0), ptr(j, 1), off, cnt); break;
    case MATMUL: g_matmul<<<blocks, j.block, 0, s>>>(ptr(j, 0), ptr(j, 1), ptr(j, 2), j.dim, off, cnt); break;
    case CONV:   g_conv<<<blocks, j.block, 0, s>>>(ptr(j, 0), ptr(j, 1), j.dim, off, cnt); break;
  }
}

void launch_slice(const Job& j, cudaStream_t s, size_t slice_in_pass) {
  size_t off = slice_in_pass * j.chunk;
  size_t cnt = std::min(j.chunk, j.items - off);
  launch_dyn(j, s, j.blocks, off, cnt);
}

int max_blocks_per_sm(Kind k, int block) {
  int n = 0;
  switch (k) {
    case VECADD: CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, g_vecadd, block, 0)); break;
    case REDUCE: CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, g_reduce, block, block * sizeof(float))); break;
    case MATMUL: CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, g_matmul, block, 0)); break;
    case CONV:   CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, g_conv, block, 0)); break;
  }
  return n;
}

// ---------------------------------------------------------------------------
// A running job: bounded outstanding slices; completion tracked by an event every 8 slices.
// ---------------------------------------------------------------------------
struct Run {
  Job* j = nullptr;
  cudaStream_t s = nullptr;
  size_t issued = 0, completed = 0;
  size_t pass = 0, cursor = 0;  // elastic: current pass and item cursor within it
  bool all_issued = false;
  std::deque<std::pair<size_t, cudaEvent_t>> marks;
};

void poll(Run& r) {
  while (!r.marks.empty()) {
    cudaError_t rc = cudaEventQuery(r.marks.front().second);
    if (rc == cudaSuccess) {
      r.completed = r.marks.front().first;
      cudaEventDestroy(r.marks.front().second);
      r.marks.pop_front();
    } else if (rc == cudaErrorNotReady) {
      break;
    } else {
      CUDA_CHECK(rc);
    }
  }
}

void pump(Run& r, size_t until, size_t cap = 64) {
  poll(r);
  const Job& j = *r.j;
  while (r.issued < until && r.issued - r.completed < cap) {
    launch_slice(j, r.s, r.issued % j.spi);
    ++r.issued;
    if (r.issued % 8 == 0 || r.issued == until) {
      cudaEvent_t e;
      CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventRecord(e, r.s));
      r.marks.push_back({r.issued, e});
    }
  }
}

// Elastic issue: each slice uses the allocation (threads) current at issue time.
void pump_dyn(Run& r, long alloc_threads, size_t cap = 64) {
  poll(r);
  const Job& j = *r.j;
  int blocks = (int)std::max<long>(1, alloc_threads / j.block);
  size_t chunk = (size_t)blocks * j.block * kItemsPerThread[j.kind];
  while (!r.all_issued && r.issued - r.completed < cap) {
    size_t cnt = std::min(chunk, j.items - r.cursor);
    launch_dyn(j, r.s, blocks, r.cursor, cnt);
    r.cursor += cnt;
    if (r.cursor >= j.items) {
      r.cursor = 0;
      if (++r.pass >= (size_t)j.iters) r.all_issued = true;
    }
    ++r.issued;
    if (r.issued % 8 == 0 || r.all_issued) {
      cudaEvent_t e;
      CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventRecord(e, r.s));
      r.marks.push_back({r.issued, e});
    }
  }
}

double remaining_frac(const Run& r) {
  const Job& j = *r.j;
  if (r.all_issued) return 0.0;
  double done = (double)r.pass * (double)j.items + (double)r.cursor;
  return std::max(0.0, 1.0 - done / ((double)j.iters * (double)j.items));
}

void drain(Run& r) {
  CUDA_CHECK(cudaStreamSynchronize(r.s));
  CUDA_CHECK(cudaGetLastError());
  for (auto& m : r.marks) cudaEventDestroy(m.second);
  r.marks.clear();
  r.completed = r.issued;
}

void reset_job(Job& j, cudaStream_t s) {
  size_t n = j.alloc_bytes / 4;
  int g = (int)std::min<size_t>((n + 255) / 256, 4096);
  g_init<<<g, 256, 0, s>>>((float*)j.base, n);
  // zero the output region so unwritten items are detectable
  switch (j.kind) {
    case VECADD: CUDA_CHECK(cudaMemsetAsync(ptr(j, 2), 0, j.arr_bytes, s)); break;
    case REDUCE: CUDA_CHECK(cudaMemsetAsync(ptr(j, 1), 0, 256, s)); break;
    case MATMUL: CUDA_CHECK(cudaMemsetAsync(ptr(j, 2), 0, j.arr_bytes, s)); break;
    case CONV:   CUDA_CHECK(cudaMemsetAsync(ptr(j, 1), 0, j.arr_bytes, s)); break;
  }
}

float rd(const float* p, size_t i) {
  float v;
  CUDA_CHECK(cudaMemcpy(&v, p + i, sizeof(float), cudaMemcpyDeviceToHost));
  return v;
}

// Sampled verification of vecadd / matmul / conv outputs. Returns number of mismatches.
int check_jobs(const std::vector<Job>& jobs) {
  int bad = 0;
  for (const Job& j : jobs) {
    if (j.kind == REDUCE) continue;
    std::vector<size_t> idx;
    int ns = j.kind == VECADD ? 64 : (j.kind == CONV ? 24 : 6);
    for (int k = 0; k < ns; ++k) idx.push_back((size_t)((double)k / ns * (double)j.items));
    idx.push_back(j.items - 1);
    if (j.kind == CONV) { idx.push_back(0); idx.push_back(j.dim - 1); idx.push_back((size_t)(j.dim - 1) * j.dim); }
    int jb = 0;
    for (size_t i : idx) {
      bool ok = true;
      if (j.kind == VECADD) {
        float a = rd(ptr(j, 0), i), b = rd(ptr(j, 1), i), c = rd(ptr(j, 2), i);
        ok = (c == a + b);
      } else if (j.kind == MATMUL) {
        int N = j.dim, r = (int)(i / N), c = (int)(i % N);
        float acc = 0.f;
        for (int k = 0; k < N; ++k) acc += rd(ptr(j, 0), (size_t)r * N + k) * rd(ptr(j, 1), (size_t)k * N + c);
        float got = rd(ptr(j, 2), i);
        ok = std::fabs(got - acc) <= 1e-3f * std::fabs(acc) + 1e-3f;
      } else {
        int W = j.dim, x = (int)(i % W), y = (int)(i / W);
        float acc = 0.f;
        for (int dy = -2; dy <= 2; ++dy) {
          int yy = std::min(std::max(y + dy, 0), W - 1);
          for (int dx = -2; dx <= 2; ++dx) {
            int xx = std::min(std::max(x + dx, 0), W - 1);
            acc += rd(ptr(j, 0), (size_t)yy * W + xx) * (1.0f / 25.0f);
          }
        }
        float got = rd(ptr(j, 1), i);
        ok = std::fabs(got - acc) <= 1e-4f * std::fabs(acc) + 1e-5f;
      }
      if (!ok) ++jb;
    }
    if (jb) std::printf("  CHECK FAIL job %d (%s): %d of %zu samples wrong\n", j.id, kKindName[j.kind], jb, idx.size());
    bad += jb;
  }
  return bad;
}

double solo_time(Job& j, cudaStream_t s) {
  reset_job(j, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  auto t0 = Clock::now();
  Run r;
  r.j = &j; r.s = s;
  while (r.completed < j.total) { pump(r, j.total); std::this_thread::yield(); }
  drain(r);
  return since(t0);
}

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------
enum Strategy { SEQ, FCFS, SJF, LJF, RR, UNLIMITED, MOLD, EQ, WORK, SRPT, SURPLUS, SJFT };
const char* kStratName[] = {"sequential", "fcfs", "sjf", "ljf", "round_robin", "unlimited",
                            "moldable_fcfs", "elastic_equal", "elastic_work", "elastic_srpt", "elastic_surplus",
                            "sjf_time"};
const int kNumStrat = 12;

struct Result {
  std::vector<double> start, end, alloc_avg;
  double makespan = 0, utilization = 0;
  int peak_threads = 0;
};

Result run_strategy(Strategy st, std::vector<Job>& jobs, std::vector<cudaStream_t>& streams,
                    long capacity, double quantum_ms) {
  const size_t N = jobs.size();
  Result res;
  res.start.assign(N, -1); res.end.assign(N, 0); res.alloc_avg.assign(N, 0);
  const bool dyn = st >= MOLD && st <= SURPLUS;  // SJFT is appended after SURPLUS but is fixed-request
  std::vector<long> cur_alloc(N, 0);
  std::vector<double> alloc_acc(N, 0.0);
  for (auto& j : jobs) reset_job(j, streams[j.id]);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::unique_ptr<Run>> runs(N);
  for (size_t i = 0; i < N; ++i) {
    runs[i] = std::make_unique<Run>();
    runs[i]->j = &jobs[i];
    runs[i]->s = streams[i];
  }

  std::vector<int> waiting;   // arrived, not yet admitted (non-RR)
  std::vector<int> running;   // admitted (non-RR)
  std::deque<int> rr_queue;   // arrived, unfinished (RR)
  long used = 0;
  bool dirty = false;
  double last_realloc = 0;
  size_t next = 0, finished = 0;
  double util_acc = 0, last_t = 0;
  auto t0 = Clock::now();

  auto account = [&](double t) {
    util_acc += (double)std::min(used, capacity) * (t - last_t);
    for (size_t i = 0; i < N; ++i) alloc_acc[i] += (double)cur_alloc[i] * (t - last_t);
    last_t = t;
  };
  auto arrive = [&](double t) {
    while (next < N && jobs[next].arrival <= t) {
      if (st == RR) rr_queue.push_back((int)next); else waiting.push_back((int)next);
      ++next;
    }
  };
  auto finish = [&](int id) {
    account(since(t0));
    res.end[id] = last_t;
    ++finished;
  };

  while (finished < N) {
    double t = since(t0);
    account(t);
    arrive(t);

    if (st == RR) {
      if (rr_queue.empty()) { std::this_thread::yield(); continue; }
      // Build a gang in queue order: every job that fits the budget (skipping ones that don't).
      std::vector<int> gang;
      long gang_threads = 0;
      for (int id : rr_queue)
        if (gang_threads + jobs[id].threads <= capacity) { gang.push_back(id); gang_threads += jobs[id].threads; }
      if (gang.empty()) gang.push_back(rr_queue.front());  // a single job larger than capacity
      used = gang_threads;
      for (int id : gang) cur_alloc[id] = jobs[id].threads;
      res.peak_threads = std::max(res.peak_threads, (int)used);
      std::vector<size_t> until(N);
      for (int id : gang) {
        Job& j = jobs[id];
        if (res.start[id] < 0) res.start[id] = since(t0);
        size_t q = (size_t)std::max<long long>(1, std::llround(quantum_ms / 1000.0 / std::max(j.slice_s, 1e-7)));
        until[id] = std::min(j.total, runs[id]->issued + q);
      }
      bool more = true;
      while (more) {
        more = false;
        for (int id : gang) {
          pump(*runs[id], until[id]);
          if (runs[id]->issued < until[id]) more = true;
        }
        if (more) std::this_thread::yield();
      }
      for (int id : gang) drain(*runs[id]);
      account(since(t0));  // the gang held `used` threads for this quantum
      for (int id : gang) cur_alloc[id] = 0;
      for (int id : gang) {
        rr_queue.erase(std::find(rr_queue.begin(), rr_queue.end(), id));
        if (runs[id]->completed >= jobs[id].total) {
          used -= jobs[id].threads;
          finish(id);
        } else {
          rr_queue.push_back(id);
        }
      }
      used = 0;
      continue;
    }

    if (dyn) {
      const int block = jobs[0].block;
      const long capB = std::max<long>(1, capacity / block);
      auto set_used = [&]() {
        used = 0;
        for (size_t i = 0; i < N; ++i) used += cur_alloc[i];
        res.peak_threads = std::max(res.peak_threads, (int)used);
      };
      auto admit_dyn = [&](int id, long a) {
        account(since(t0));
        cur_alloc[id] = a;
        res.start[id] = last_t;
        running.push_back(id);
        waiting.erase(std::find(waiting.begin(), waiting.end(), id));
        set_used();
        dirty = true;
      };
      if (st == MOLD) {
        while (!waiting.empty()) {
          int id = waiting.front();
          long req = jobs[id].threads, freeT = capacity - used;
          long a = std::min(req, freeT / block * block);
          long mn = std::max<long>(block, (req / 8) / block * block);
          if (a < mn) break;
          admit_dyn(id, a);
        }
      } else {
        while (!waiting.empty()) admit_dyn(waiting.front(), block);  // placeholder, realloc below
      }
      double now = since(t0);
      if (st != MOLD && !running.empty() && (st == EQ ? dirty : (dirty || now - last_realloc > 0.1))) {
        // recompute allocations (in blocks) for all running jobs
        const long K = (long)running.size();
        std::vector<long> blk(K, 1);
        if (st == SURPLUS) {
          if (K < capB) {
            long sumB = 0;
            for (long k = 0; k < K; ++k) { blk[k] = std::max<long>(1, jobs[running[k]].blocks); sumB += blk[k]; }
            if (sumB > capB) {  // scale requests down proportionally, >= 1 block each
              long s2 = 0;
              for (long k = 0; k < K; ++k) {
                blk[k] = std::max<long>(1, blk[k] * capB / sumB);
                s2 += blk[k];
              }
              while (s2 > capB) {  // trim the largest until it fits
                long m = (long)(std::max_element(blk.begin(), blk.end()) - blk.begin());
                if (blk[m] <= 1) break;
                --blk[m]; --s2;
              }
              sumB = s2;
            }
            long R = capB - sumB;
            if (R > 0) {
              std::vector<double> rem(K);
              double sw = 0;
              for (long k = 0; k < K; ++k) {
                rem[k] = jobs[running[k]].solo_s * remaining_frac(*runs[running[k]]);
                sw += rem[k];
              }
              long given = 0;
              std::vector<std::pair<double, long>> frac;
              for (long k = 0; k < K; ++k) {
                double share = sw > 0 ? R * rem[k] / sw : (double)R / K;
                long f = (long)std::floor(share);
                blk[k] += f; given += f;
                frac.push_back({share - f, k});
              }
              std::sort(frac.begin(), frac.end(), [](auto& a, auto& b) { return a.first > b.first; });
              for (long q = 0; q < R - given && q < K; ++q) blk[frac[q].second] += 1;
            }
          }
        } else if (K < capB) {
          if (st == EQ) {
            for (long k = 0; k < K; ++k) blk[k] = capB / K + (k < capB % K ? 1 : 0);
          } else {
            std::vector<double> rem(K);
            for (long k = 0; k < K; ++k) rem[k] = jobs[running[k]].solo_s * remaining_frac(*runs[running[k]]);
            if (st == WORK) {
              double sw = 0;
              for (double w : rem) sw += w;
              long R = capB - K, given = 0;
              std::vector<std::pair<double, long>> frac;
              for (long k = 0; k < K; ++k) {
                double share = sw > 0 ? R * rem[k] / sw : (double)R / K;
                long f = (long)std::floor(share);
                blk[k] += f; given += f;
                frac.push_back({share - f, k});
              }
              std::sort(frac.begin(), frac.end(), [](auto& a, auto& b) { return a.first > b.first; });
              for (long q = 0; q < R - given && q < K; ++q) blk[frac[q].second] += 1;
            } else {  // SRPT
              std::vector<long> ord(K);
              std::iota(ord.begin(), ord.end(), 0);
              std::stable_sort(ord.begin(), ord.end(), [&](long a, long b) { return rem[a] < rem[b]; });
              long sat = std::max<long>(1, capB / 2), left = capB;
              for (long q = 0; q < K; ++q) {
                long avail = left - (K - 1 - q);
                long give = std::max<long>(1, std::min(sat, avail));
                blk[ord[q]] = give; left -= give;
              }
              if (left > 0) blk[ord[K - 1]] += left;
            }
          }
        }
        account(since(t0));
        for (long k = 0; k < K; ++k) cur_alloc[running[k]] = blk[k] * block;
        set_used();
        last_realloc = since(t0);
        dirty = false;
      }
      if (running.empty()) { std::this_thread::yield(); continue; }
      for (size_t i = 0; i < running.size();) {
        int id = running[i];
        Run& r = *runs[id];
        pump_dyn(r, cur_alloc[id]);
        if (r.all_issued && r.completed >= r.issued) {
          drain(r);
          account(since(t0));
          cur_alloc[id] = 0;
          set_used();
          finish(id);
          running.erase(running.begin() + i);
          dirty = true;
        } else {
          ++i;
        }
      }
      std::this_thread::yield();
      continue;
    }

    // ---- admission (non-preemptive strategies) ----
    std::vector<int> order = waiting;  // arrival order
    if (st == SJF)
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return jobs[a].threads < jobs[b].threads; });
    if (st == LJF)
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return jobs[a].threads > jobs[b].threads; });
    if (st == SJFT) {  // same estimate as the elastic allocators: solo_s x remaining fraction (issued/total here)
      auto rem = [&](int id) { return jobs[id].solo_s * (1.0 - (double)runs[id]->issued / (double)jobs[id].total); };
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rem(a) < rem(b); });
    }
    for (int id : order) {
      bool fits = used + jobs[id].threads <= capacity || running.empty();  // oversize job runs alone
      bool admit = false;
      if (st == SEQ) admit = running.empty();
      else if (st == UNLIMITED) admit = true;
      else admit = fits;
      if (!admit) {
        if (st == LJF || st == SJFT) continue;  // backfill: try the next candidate
        break;                    // fcfs / sjf / sequential: stop at the first job that does not fit
      }
      account(since(t0));
      used += jobs[id].threads;
      cur_alloc[id] = jobs[id].threads;
      res.peak_threads = std::max(res.peak_threads, (int)used);
      res.start[id] = last_t;
      running.push_back(id);
      waiting.erase(std::find(waiting.begin(), waiting.end(), id));
    }

    if (running.empty()) { std::this_thread::yield(); continue; }
    for (size_t i = 0; i < running.size();) {
      int id = running[i];
      Run& r = *runs[id];
      pump(r, jobs[id].total);
      if (r.completed >= jobs[id].total) {
        drain(r);
        account(since(t0));
        used -= jobs[id].threads;
        cur_alloc[id] = 0;
        finish(id);
        running.erase(running.begin() + i);
      } else {
        ++i;
      }
    }
    std::this_thread::yield();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  for (size_t i = 0; i < N; ++i) {
    res.makespan = std::max(res.makespan, res.end[i]);
    double span = res.end[i] - res.start[i];
    res.alloc_avg[i] = span > 0 ? alloc_acc[i] / span : 0;
  }
  res.utilization = util_acc / (res.makespan * (double)capacity);
  return res;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t c = s.find(',', pos);
    if (c == std::string::npos) c = s.size();
    if (c > pos) v.push_back(s.substr(pos, c - pos));
    pos = c + 1;
  }
  return v;
}

struct Args {
  std::vector<int> threads{768, 1536, 3072, 6144, 12288, 18432, 21504};
  std::vector<int> data_mb{8, 16, 32, 48, 64, 96, 128};
  std::vector<int> blocks{256};
  int samples = 2, seed = 1;
  long capacity = 0;  // 0 = derive from the device
  double arrival_frac = 0.25, quantum_ms = 5.0, iters_scale = 1.0;
  std::vector<std::string> strategies{"sequential", "fcfs", "sjf", "ljf", "round_robin", "unlimited",
                                      "moldable_fcfs", "elastic_equal", "elastic_work", "elastic_srpt",
                                      "elastic_surplus", "sjf_time"};
  bool check = false;
  int work_seed = 12345;
  std::string mix = "shuffled";  // shuffled: data size independent of threads; proportional: matched
  std::string outdir = "data/tsched";
  // slicing-overhead mode (enabled by --overhead)
  std::string overhead;  // output CSV
  int reps = 10;
  std::vector<double> slice_mults{0.25, 0.5, 1, 2, 4, 8, 16};
  std::vector<int> overhead_mb{8, 48};
  double max_slice_ms = 500.0;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
      return argv[++i];
    };
    auto ints = [&]() { std::vector<int> v; for (auto& s : split(val())) v.push_back(std::atoi(s.c_str())); return v; };
    if (k == "--threads") a.threads = ints();
    else if (k == "--data-mb") a.data_mb = ints();
    else if (k == "--block") a.blocks = ints();
    else if (k == "--samples") a.samples = std::atoi(val().c_str());
    else if (k == "--seed") a.seed = std::atoi(val().c_str());
    else if (k == "--capacity") a.capacity = std::atol(val().c_str());
    else if (k == "--arrival-frac") a.arrival_frac = std::atof(val().c_str());
    else if (k == "--quantum-ms") a.quantum_ms = std::atof(val().c_str());
    else if (k == "--iters-scale") a.iters_scale = std::atof(val().c_str());
    else if (k == "--strategies") a.strategies = split(val());
    else if (k == "--outdir") a.outdir = val();
    else if (k == "--check") a.check = true;
    else if (k == "--work-seed") a.work_seed = std::atoi(val().c_str());
    else if (k == "--mix") a.mix = val();
    else if (k == "--overhead") a.overhead = val();
    else if (k == "--reps") a.reps = std::atoi(val().c_str());
    else if (k == "--slice-mults") { a.slice_mults.clear(); for (auto& s : split(val())) a.slice_mults.push_back(std::atof(s.c_str())); }
    else if (k == "--overhead-mb") a.overhead_mb = ints();
    else if (k == "--max-slice-ms") a.max_slice_ms = std::atof(val().c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(1); }
  }
  if (a.threads.size() != a.data_mb.size()) {
    std::fprintf(stderr, "--threads and --data-mb need the same number of entries\n");
    std::exit(1);
  }
  return a;
}

// ---------------------------------------------------------------------------
// Slicing-overhead mode: solo runtime of one job as a function of the slice size.
// ---------------------------------------------------------------------------
// Successive launches alternate between grids A and B (A == B: constant grid).
struct Cond {
  const char* mode;  // const (requested grid), half (half grid), alt (alternating requested / half)
  int blocks_a, blocks_b;
  size_t chunk_a, chunk_b;  // items per launch on each grid
  std::string labels;       // slice multipliers that map to this chunk, '|' separated
};

struct Timing {
  double seconds = 0;
  size_t launches = 0;
  double items_a = 0;  // items processed by grid-A launches
  int queue_cap = 0;
};

// Same issue loop as pump_dyn (cursor per pass, 64 outstanding launches, event every 8). The queue is shortened
// only when 64 launches would hold more than max_slice_ms of work.
Timing run_sliced(Job& j, cudaStream_t s, const Cond& c, double pass_s, double max_slice_ms) {
  reset_job(j, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  double est = std::max(pass_s * (double)c.chunk_a / (double)j.items,
                        pass_s * (double)c.chunk_b / (double)j.items * (double)c.blocks_a / (double)c.blocks_b);
  Timing res;
  res.queue_cap = (int)std::min(64.0, std::max(2.0, std::floor(max_slice_ms / 1000.0 / std::max(est, 1e-9))));
  const size_t every = (size_t)std::min(8, std::max(1, res.queue_cap / 2));
  Run r;
  r.j = &j; r.s = s;
  auto t0 = Clock::now();
  while (!r.all_issued || r.completed < r.issued) {
    poll(r);
    while (!r.all_issued && r.issued - r.completed < (size_t)res.queue_cap) {
      const bool a = (r.issued % 2) == 0;
      const int blocks = a ? c.blocks_a : c.blocks_b;
      const size_t cnt = std::min(a ? c.chunk_a : c.chunk_b, j.items - r.cursor);
      launch_dyn(j, s, blocks, r.cursor, cnt);
      if (a) res.items_a += (double)cnt;
      r.cursor += cnt;
      if (r.cursor >= j.items) {
        r.cursor = 0;
        if (++r.pass >= (size_t)j.iters) r.all_issued = true;
      }
      ++r.issued;
      if (r.issued % every == 0 || r.all_issued) {
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(e, s));
        r.marks.push_back({r.issued, e});
      }
    }
    std::this_thread::yield();
  }
  drain(r);
  res.seconds = since(t0);
  res.launches = r.issued;
  return res;
}

// check_jobs skips reduce; here its accumulated sum is compared with the CPU value (coarse: float atomics).
int check_overhead(const Job& j) {
  if (j.kind != REDUCE) return check_jobs({j});
  double sum = 0;
  for (size_t t = 0; t < j.items; ++t) sum += (double)((t * 7u + 3u) % 13u) * 0.25 + 0.25;
  sum *= j.iters;
  double got = rd(ptr(j, 1), 0);
  bool ok = std::fabs(got - sum) <= 1e-3 * sum;
  if (!ok) std::printf("  CHECK FAIL reduce: got %.8g expected %.8g\n", got, sum);
  return ok ? 0 : 1;
}

int run_overhead(const Args& args) {
  const int block = args.blocks[0];
  struct Cfg { Job j; double pass_s = 0; std::vector<Cond> conds; };
  std::vector<Cfg> cfgs;
  size_t max_alloc = 0;
  for (int mb : args.overhead_mb)
    for (int k = 0; k < 4; ++k)
      for (int t : args.threads) {
        Cfg c;
        c.j.id = (int)cfgs.size(); c.j.kind = (Kind)k; c.j.threads_req = t; c.j.data_mb = mb;
        size_job(c.j, args.iters_scale);
        configure(c.j, block);
        max_alloc = std::max(max_alloc, c.j.alloc_bytes);
        cfgs.push_back(c);
      }
  char* buf = nullptr;
  CUDA_CHECK(cudaMalloc(&buf, max_alloc));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  auto parent = std::filesystem::path(args.overhead).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  FILE* f = std::fopen(args.overhead.c_str(), "w");
  if (!f) { std::fprintf(stderr, "cannot write to %s\n", args.overhead.c_str()); return 1; }
  std::fprintf(f, "data_mb,kernel,threads,blocks,items,iters,rep,order,mode,mults,blocks_b,chunk_a,chunk_b,queue_cap,launches,items_a_frac,seconds,check_bad\n");

  // calibrate with default slicing (to bound the largest launch), then build the conditions
  for (auto& c : cfgs) {
    Job& j = c.j;
    j.base = buf;
    solo_time(j, s);
    c.pass_s = solo_time(j, s) / j.iters;
    const size_t base = (size_t)j.threads * kItemsPerThread[j.kind];
    const size_t def = std::min(base, j.items);  // the experiment's slice
    const double lim = (double)j.items * args.max_slice_ms / 1000.0 / c.pass_s;
    const size_t cap = lim >= (double)j.items ? j.items : std::max<size_t>(1, (size_t)lim);
    const size_t largest = std::max(cap, def);  // at most one pass per launch
    auto add = [&](size_t chunk, const std::string& label) {
      for (auto& q : c.conds)
        if (q.chunk_a == chunk) { q.labels += "|" + label; return; }
      c.conds.push_back({"const", j.blocks, j.blocks, chunk, chunk, label});
    };
    for (double m : args.slice_mults) {
      size_t chunk = (size_t)std::max(1.0, std::round((double)base * m));
      chunk = std::min(chunk, m > 1.0 ? largest : j.items);
      char label[32];
      std::snprintf(label, sizeof(label), "%g", m);
      add(chunk, label);
    }
    add(largest, "max");
    const int half = std::max(1, j.blocks / 2);
    const size_t half_chunk = std::min((size_t)half * block * kItemsPerThread[j.kind], j.items);
    c.conds.push_back({"half", half, half, half_chunk, half_chunk, "1"});
    c.conds.push_back({"alt", j.blocks, half, def, half_chunk, "1"});
  }

  std::mt19937 rng(args.seed);
  int failures = 0;
  long order = 0;
  // rep -1: verification pass (outputs checked, timings not analysed); reps 0..R-1: timed
  for (int rep = -1; rep < args.reps; ++rep) {
    std::vector<int> ci(cfgs.size());
    std::iota(ci.begin(), ci.end(), 0);
    std::shuffle(ci.begin(), ci.end(), rng);
    auto t_rep = Clock::now();
    for (int i : ci) {
      Cfg& c = cfgs[i];
      Job& j = c.j;
      solo_time(j, s);  // warm-up for this block of conditions
      std::vector<int> qi(c.conds.size());
      std::iota(qi.begin(), qi.end(), 0);
      std::shuffle(qi.begin(), qi.end(), rng);
      for (int q : qi) {
        const Cond& cd = c.conds[q];
        Timing t = run_sliced(j, s, cd, c.pass_s, args.max_slice_ms);
        int bad = -1;
        if (rep < 0) { bad = check_overhead(j); failures += bad > 0; }
        std::fprintf(f, "%d,%s,%d,%d,%zu,%d,%d,%ld,%s,%s,%d,%zu,%zu,%d,%zu,%.6f,%.6f,%d\n", j.data_mb,
                     kKindName[j.kind], j.threads, j.blocks, j.items, j.iters, rep, order++, cd.mode,
                     cd.labels.c_str(), cd.blocks_b, cd.chunk_a, cd.chunk_b, t.queue_cap, t.launches,
                     t.items_a / ((double)j.items * j.iters), t.seconds, bad);
      }
      std::fflush(f);
    }
    std::printf("overhead rep %d done in %.1f s%s\n", rep, since(t_rep),
                rep < 0 ? (failures ? " (CHECK FAILURES)" : " (all outputs verified)") : "");
    std::fflush(stdout);
    if (failures) break;
  }
  std::fclose(f);
  cudaStreamDestroy(s);
  cudaFree(buf);
  return failures ? 2 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args args = parse(argc, argv);
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s | %d SMs x %d threads/SM | quantum %.1f ms\n", prop.name,
              prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor, args.quantum_ms);

  float filt[25];
  for (auto& f : filt) f = 1.0f / 25.0f;
  CUDA_CHECK(cudaMemcpyToSymbol(c_filt, filt, sizeof(filt)));
  if (!args.overhead.empty()) return run_overhead(args);

  // Jobs: thread class i, sample s. Kernel cycles with i and s. Work (data size) is assigned by a
  // fixed shuffle so it is NOT correlated with the thread count.
  std::vector<Job> jobs;
  std::mt19937 work_rng(args.work_seed);
  const size_t C = args.threads.size();
  if (args.mix != "shuffled" && args.mix != "proportional") {
    std::fprintf(stderr, "--mix must be shuffled or proportional\n");
    return 1;
  }
  for (int s = 0; s < args.samples; ++s) {
    std::vector<int> perm(C);
    std::iota(perm.begin(), perm.end(), 0);
    if (args.mix == "shuffled") std::shuffle(perm.begin(), perm.end(), work_rng);
    for (size_t i = 0; i < C; ++i) {
      Job j;
      j.kind = (Kind)((i + 2 * s) % 4);
      j.threads_req = args.threads[i];
      j.data_mb = args.data_mb[perm[i]];
      size_job(j, args.iters_scale);
      jobs.push_back(j);
    }
  }
  const size_t NJ = jobs.size();

  size_t need = 0;
  for (auto& j : jobs) need += j.alloc_bytes;
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  std::printf("jobs: %zu | device memory for all jobs: %.0f MiB (free %.0f MiB)\n", NJ,
              need / (double)MiB, free_b / (double)MiB);
  if (need > free_b * 0.9) { std::fprintf(stderr, "not enough device memory; lower --data-mb\n"); return 1; }
  for (auto& j : jobs) CUDA_CHECK(cudaMalloc(&j.base, j.alloc_bytes));

  std::vector<cudaStream_t> streams(NJ);
  for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  std::filesystem::create_directories(args.outdir);
  FILE* fj = std::fopen((args.outdir + "/jobs.csv").c_str(), "w");
  FILE* fsum = std::fopen((args.outdir + "/summary.csv").c_str(), "w");
  if (!fj || !fsum) { std::fprintf(stderr, "cannot write to %s\n", args.outdir.c_str()); return 1; }
  std::fprintf(fj, "block,capacity,strategy,job_id,kernel,threads,blocks,data_mb,arrival_s,start_s,end_s,wait_s,turnaround_s,solo_s,slowdown,alloc_avg\n");
  std::fprintf(fsum, "block,capacity,strategy,makespan_s,mean_wait_s,mean_turnaround_s,max_turnaround_s,mean_slowdown,max_slowdown,utilization,peak_threads\n");

  bool arrivals_set = false;
  int check_failures = 0;
  for (int block : args.blocks) {
    long capacity = args.capacity;
    if (capacity == 0) {
      int min_bps = 1 << 30;
      for (int k = 0; k < 4; ++k) min_bps = std::min(min_bps, max_blocks_per_sm((Kind)k, block));
      capacity = (long)prop.multiProcessorCount * min_bps * block;
    }
    for (auto& j : jobs) configure(j, block);
    std::printf("\n=== block size %d | thread capacity %ld ===\n", block, capacity);

    // id = position in arrival order (set once); solo times re-measured per block size
    double sum_solo = 0;
    for (auto& j : jobs) {
      j.solo_s = solo_time(j, streams[0]);
      j.slice_s = j.solo_s / (double)j.total;
      sum_solo += j.solo_s;
    }
    if (!arrivals_set) {
      std::mt19937 rng(args.seed);
      std::uniform_real_distribution<double> U(0.0, args.arrival_frac * sum_solo);
      for (auto& j : jobs) j.arrival = U(rng);
      std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.arrival < b.arrival; });
      for (size_t i = 0; i < NJ; ++i) jobs[i].id = (int)i;
      arrivals_set = true;
    }
    std::printf("sum of solo times %.2f s | arrival window %.2f s\n", sum_solo, jobs.back().arrival);
    for (auto& j : jobs)
      std::printf("  job %2d %-6s threads %5d (%3d blocks) data %4d MiB  solo %.3f s  arrives %.3f s\n", j.id,
                  kKindName[j.kind], j.threads, j.blocks, j.data_mb, j.solo_s, j.arrival);

    for (const auto& name : args.strategies) {
      int si = -1;
      for (int i = 0; i < kNumStrat; ++i) if (name == kStratName[i]) si = i;
      if (si < 0) { std::fprintf(stderr, "unknown strategy %s\n", name.c_str()); return 1; }
      Result r = run_strategy((Strategy)si, jobs, streams, capacity, args.quantum_ms);

      double wait = 0, turn = 0, maxturn = 0, sd = 0, maxsd = 0;
      for (auto& j : jobs) {
        double w = r.start[j.id] - j.arrival, tt = r.end[j.id] - j.arrival, s = tt / j.solo_s;
        wait += w; turn += tt; sd += s;
        maxturn = std::max(maxturn, tt); maxsd = std::max(maxsd, s);
        std::fprintf(fj, "%d,%ld,%s,%d,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.3f,%.1f\n", block, capacity,
                     name.c_str(), j.id, kKindName[j.kind], j.threads, j.blocks, j.data_mb, j.arrival,
                     r.start[j.id], r.end[j.id], w, tt, j.solo_s, s, r.alloc_avg[j.id]);
      }
      std::fprintf(fsum, "%d,%ld,%s,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%d\n", block, capacity, name.c_str(),
                   r.makespan, wait / NJ, turn / NJ, maxturn, sd / NJ, maxsd, r.utilization, r.peak_threads);
      if (args.check) {
        int bad = check_jobs(jobs);
        std::printf("  check %-14s %s\n", name.c_str(), bad ? "FAILED" : "OK");
        if (bad) ++check_failures;
      }
      std::fflush(fj);
      std::fflush(fsum);
      std::printf("%-12s makespan %7.3f s | wait %6.3f | turnaround %6.3f | slowdown %6.2f (max %6.2f) | util %4.0f%% | peak %d\n",
                  name.c_str(), r.makespan, wait / NJ, turn / NJ, sd / NJ, maxsd, 100 * r.utilization, r.peak_threads);
    }
  }
  for (auto& j : jobs) cudaFree(j.base);
  std::fclose(fj);
  std::fclose(fsum);
  std::printf("\nwrote %s/{jobs,summary}.csv\n", args.outdir.c_str());
  if (args.check) std::printf("check: %s\n", check_failures ? "FAILURES" : "all strategies verified");
  return check_failures ? 2 : 0;
}
