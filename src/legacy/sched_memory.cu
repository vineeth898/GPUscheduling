// GPU job-scheduling experiment under a fixed device-memory budget.
//
// 14 jobs (sizes 16..448 MiB, 2 samples each, mixed kernels) arrive at random times.
// Only `--budget-mb` (default 512) of GPU memory may be resident at once, so the
// scheduler decides which jobs to admit and run concurrently (one CUDA stream per job).
//
// Strategies:
//   sequential   FCFS, one job at a time
//   all_compete  admit every arrived job that fits (first-fit, arrival order), all run concurrently
//   sjf_fit      shortest predicted job first; then the next shortest that still fits
//   ljf_fit      longest predicted job first; then the next longest that still fits
//   round_robin  preemptive time-slicing: resident jobs get one quantum each, cyclically
//
// Work is issued as small "slices" (~0.1-10 ms each) so jobs can be preempted at slice
// boundaries and no single kernel trips the Windows 2 s GPU watchdog.
//
//   sched [--budget-mb 512] [--sizes 16,32,64,128,256,384,448] [--samples 2] [--seed 1]
//         [--block 256[,64,...]] [--arrival-frac 0.5] [--quantum-ms 2] [--iters-scale 1]
//         [--strategies sequential,all_compete,sjf_fit,ljf_fit,round_robin]
//         [--oracle] [--outdir data/sched]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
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
// Sliced kernels: each call processes items [off, off+cnt) of one iteration.
// ---------------------------------------------------------------------------
__global__ void s_vecadd(const float* a, const float* b, float* c, size_t off, size_t cnt) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < cnt) c[off + t] = a[off + t] + b[off + t];
}

__global__ void s_reduce(const float* in, float* out, size_t off, size_t cnt) {
  extern __shared__ float sh[];
  float s = 0.f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += stride)
    s += in[off + i];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (unsigned o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

__global__ void s_matmul(const float* A, const float* B, float* C, int N, size_t off, size_t cnt) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt) return;
  size_t idx = off + t;
  int r = (int)(idx / N), c = (int)(idx % N);
  float acc = 0.f;
  for (int k = 0; k < N; ++k) acc += A[(size_t)r * N + k] * B[(size_t)k * N + c];
  C[idx] = acc;
}

__constant__ float c_filt[25];

__global__ void s_conv(const float* in, float* out, int W, size_t off, size_t cnt) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt) return;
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

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------
enum Kind { VECADD = 0, REDUCE = 1, MATMUL = 2, CONV = 3 };
const char* kKindName[] = {"vecadd", "reduce", "matmul", "conv"};
const int kBaseIters[] = {50, 100, 1, 10};
const size_t kChunk[] = {1u << 22, 1u << 22, 1u << 16, 1u << 20};  // items per slice

struct Job {
  int id = 0;
  Kind kind = VECADD;
  int size_mb = 0;
  double arrival = 0;       // seconds after strategy start
  int iters = 1;            // kernel launches (full passes) in the job
  size_t items = 0;         // items per pass
  size_t chunk = 0, spi = 0, total = 0;  // slice size, slices per pass, total slices
  int dim = 0;              // matmul N / conv W
  size_t arr_bytes = 0, alloc_bytes = 0;
  double work = 0;          // per-pass work, in millions of items (matmul: N^3)
  double pred_s = 0, solo_s = 0;
  char* base = nullptr;     // device memory once admitted
};

Job make_job(Kind k, int size_mb, double iters_scale) {
  Job j;
  j.kind = k;
  j.size_mb = size_mb;
  size_t bytes = (size_t)size_mb * MiB;
  switch (k) {
    case VECADD: {
      size_t n = (bytes / 12) / 64 * 64;
      j.items = n; j.arr_bytes = n * 4; j.alloc_bytes = 3 * j.arr_bytes; j.work = n / 1e6;
      break;
    }
    case REDUCE: {
      size_t n = ((bytes - 256) / 4) / 64 * 64;
      j.items = n; j.arr_bytes = n * 4; j.alloc_bytes = n * 4 + 256; j.work = n / 1e6;
      break;
    }
    case MATMUL: {
      int N = (int)std::sqrt((double)bytes / 12.0) / 8 * 8;
      j.dim = N; j.items = (size_t)N * N; j.arr_bytes = j.items * 4;
      j.alloc_bytes = 3 * j.arr_bytes; j.work = (double)N * N * N / 1e6;
      break;
    }
    case CONV: {
      int W = (int)std::sqrt((double)bytes / 8.0) / 8 * 8;
      j.dim = W; j.items = (size_t)W * W; j.arr_bytes = j.items * 4;
      j.alloc_bytes = 2 * j.arr_bytes; j.work = j.items / 1e6;
      break;
    }
  }
  j.chunk = kChunk[k];
  j.spi = (j.items + j.chunk - 1) / j.chunk;
  j.iters = std::max(1, (int)std::llround(kBaseIters[k] * iters_scale));
  j.total = (size_t)j.iters * j.spi;
  return j;
}

float* ptr(const Job& j, int i) { return (float*)(j.base + (size_t)i * j.arr_bytes); }

void launch_slice(const Job& j, int block, cudaStream_t s, size_t slice_in_pass) {
  size_t off = slice_in_pass * j.chunk;
  size_t cnt = std::min(j.chunk, j.items - off);
  unsigned grid = (unsigned)((cnt + block - 1) / block);
  switch (j.kind) {
    case VECADD:
      s_vecadd<<<grid, block, 0, s>>>(ptr(j, 0), ptr(j, 1), ptr(j, 2), off, cnt);
      break;
    case REDUCE: {
      size_t per = (size_t)block * 4;
      unsigned g = (unsigned)std::max<size_t>(1, std::min<size_t>((cnt + per - 1) / per, 2048));
      s_reduce<<<g, block, block * sizeof(float), s>>>(ptr(j, 0), ptr(j, 1), off, cnt);
      break;
    }
    case MATMUL:
      s_matmul<<<grid, block, 0, s>>>(ptr(j, 0), ptr(j, 1), ptr(j, 2), j.dim, off, cnt);
      break;
    case CONV:
      s_conv<<<grid, block, 0, s>>>(ptr(j, 0), ptr(j, 1), j.dim, off, cnt);
      break;
  }
}

// ---------------------------------------------------------------------------
// Device-memory arena with a hard budget (first-fit, coalescing free list)
// ---------------------------------------------------------------------------
struct Arena {
  char* base = nullptr;
  size_t cap;
  std::map<size_t, size_t> free_list;  // offset -> size
  explicit Arena(size_t c) : cap(c) {
    CUDA_CHECK(cudaMalloc(&base, cap));
    free_list[0] = cap;
  }
  ~Arena() { cudaFree(base); }
  bool alloc(size_t bytes, size_t& off) {
    for (auto it = free_list.begin(); it != free_list.end(); ++it) {
      if (it->second >= bytes) {
        off = it->first;
        size_t rem = it->second - bytes;
        free_list.erase(it);
        if (rem) free_list[off + bytes] = rem;
        return true;
      }
    }
    return false;
  }
  void release(size_t off, size_t bytes) {
    auto it = free_list.emplace(off, bytes).first;
    auto nx = std::next(it);
    if (nx != free_list.end() && it->first + it->second == nx->first) {
      it->second += nx->second;
      free_list.erase(nx);
    }
    if (it != free_list.begin()) {
      auto pv = std::prev(it);
      if (pv->first + pv->second == it->first) {
        pv->second += it->second;
        free_list.erase(it);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// A running job: slices are issued with a bounded number outstanding; completion is
// tracked with an event after every 8 slices.
// ---------------------------------------------------------------------------
struct Run {
  Job* j = nullptr;
  cudaStream_t s = nullptr;
  size_t off = 0;  // arena offset
  size_t issued = 0, completed = 0;
  std::deque<std::pair<size_t, cudaEvent_t>> marks;
  double start = 0;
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

void pump(Run& r, int block, size_t until, size_t cap = 128) {
  poll(r);
  const Job& j = *r.j;
  while (r.issued < until && r.issued - r.completed < cap) {
    launch_slice(j, block, r.s, r.issued % j.spi);
    ++r.issued;
    if (r.issued % 8 == 0 || r.issued == j.total) {
      cudaEvent_t e;
      CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventRecord(e, r.s));
      r.marks.push_back({r.issued, e});
    }
  }
}

void drain(Run& r) {  // wait for everything issued so far
  CUDA_CHECK(cudaStreamSynchronize(r.s));
  CUDA_CHECK(cudaGetLastError());
  for (auto& m : r.marks) cudaEventDestroy(m.second);
  r.marks.clear();
  r.completed = r.issued;
}

void admit(Run& r, Job& j, Arena& ar, size_t off, cudaStream_t s, double now) {
  j.base = ar.base + off;
  r.j = &j; r.s = s; r.off = off; r.issued = r.completed = 0; r.start = now;
  CUDA_CHECK(cudaMemsetAsync(j.base, 0, j.alloc_bytes, s));
}

// Run one job alone (arena must be empty). Returns elapsed seconds.
double solo_time(Job& j, int block, Arena& ar, cudaStream_t s) {
  size_t off;
  if (!ar.alloc(j.alloc_bytes, off)) { std::fprintf(stderr, "job does not fit the budget\n"); std::exit(1); }
  auto t0 = Clock::now();
  Run r;
  admit(r, j, ar, off, s, 0);
  while (r.completed < j.total) {
    pump(r, block, j.total);
    std::this_thread::yield();
  }
  drain(r);
  double t = since(t0);
  ar.release(off, j.alloc_bytes);
  return t;
}

// ---------------------------------------------------------------------------
// Runtime predictor: per kernel, time_per_pass ~= a * work + b * slices_per_pass
// ---------------------------------------------------------------------------
struct Model { double a = 0, b = 0; };

Model fit(const std::vector<std::array<double, 3>>& pts) {  // {work, slices, seconds}
  double Sww = 0, Sws = 0, Sss = 0, Swt = 0, Sst = 0;
  for (auto& p : pts) {
    Sww += p[0] * p[0]; Sws += p[0] * p[1]; Sss += p[1] * p[1];
    Swt += p[0] * p[2]; Sst += p[1] * p[2];
  }
  double det = Sww * Sss - Sws * Sws;
  Model m;
  if (std::fabs(det) > 1e-9 * Sww * Sss) {
    m.a = (Swt * Sss - Sst * Sws) / det;
    m.b = (Sww * Sst - Sws * Swt) / det;
  }
  if (!(m.a > 0) || m.b < 0) { m.a = Swt / Sww; m.b = 0; }
  return m;
}

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------
enum Strategy { SEQ, ALL, SJF, LJF, RR };
const char* kStratName[] = {"sequential", "all_compete", "sjf_fit", "ljf_fit", "round_robin"};

struct Result { std::vector<double> start, end; double makespan = 0; };

Result run_strategy(Strategy st, int block, std::vector<Job>& jobs, Arena& ar,
                    std::vector<cudaStream_t>& streams, double quantum_ms, bool oracle) {
  const size_t N = jobs.size();
  Result res;
  res.start.assign(N, 0); res.end.assign(N, 0);
  auto est = [&](int id) { return oracle ? jobs[id].solo_s : jobs[id].pred_s; };

  std::vector<int> waiting;
  std::vector<std::unique_ptr<Run>> running;
  size_t next = 0, finished = 0, cursor = 0;
  auto t0 = Clock::now();

  while (finished < N) {
    double t = since(t0);
    while (next < N && jobs[next].arrival <= t) waiting.push_back((int)next++);

    // ---- admission ----
    std::vector<int> order = waiting;  // arrival order
    if (st == SJF) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return est(a) < est(b); });
    if (st == LJF) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return est(a) > est(b); });
    for (int id : order) {
      if (st == SEQ && !running.empty()) break;
      size_t off;
      if (ar.alloc(jobs[id].alloc_bytes, off)) {  // otherwise skip: try the next feasible job
        auto r = std::make_unique<Run>();
        admit(*r, jobs[id], ar, off, streams[id], since(t0));
        res.start[id] = r->start;
        running.push_back(std::move(r));
        waiting.erase(std::find(waiting.begin(), waiting.end(), id));
      }
    }

    // ---- execution ----
    if (running.empty()) {
      std::this_thread::yield();  // idle until the next arrival
      continue;
    }
    if (st == RR) {
      if (cursor >= running.size()) cursor = 0;
      Run& r = *running[cursor];
      const Job& j = *r.j;
      double slice_ms = est(j.id) * 1000.0 / (double)j.total;
      size_t q = (size_t)std::max(1.0, std::llround(quantum_ms / std::max(slice_ms, 1e-6)) * 1.0);
      size_t until = std::min(j.total, r.issued + q);
      while (r.issued < until) { pump(r, block, until); std::this_thread::yield(); }
      drain(r);
      if (r.completed >= j.total) {
        res.end[j.id] = since(t0);
        ar.release(r.off, j.alloc_bytes);
        running.erase(running.begin() + cursor);
        ++finished;
      } else {
        ++cursor;
      }
    } else {
      for (size_t i = 0; i < running.size();) {
        Run& r = *running[i];
        pump(r, block, r.j->total);
        if (r.completed >= r.j->total) {
          drain(r);
          res.end[r.j->id] = since(t0);
          ar.release(r.off, r.j->alloc_bytes);
          running.erase(running.begin() + i);
          ++finished;
        } else {
          ++i;
        }
      }
      std::this_thread::yield();
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  for (size_t i = 0; i < N; ++i) res.makespan = std::max(res.makespan, res.end[i]);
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
  int budget_mb = 512, samples = 2, seed = 1;
  std::vector<int> sizes{16, 32, 64, 128, 256, 384, 448};
  std::vector<int> blocks{256};
  double arrival_frac = 0.5, quantum_ms = 2.0, iters_scale = 1.0;
  std::vector<std::string> strategies{"sequential", "all_compete", "sjf_fit", "ljf_fit", "round_robin"};
  bool oracle = false;
  std::string outdir = "data/sched";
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
    if (k == "--budget-mb") a.budget_mb = std::atoi(val().c_str());
    else if (k == "--samples") a.samples = std::atoi(val().c_str());
    else if (k == "--seed") a.seed = std::atoi(val().c_str());
    else if (k == "--sizes") a.sizes = ints();
    else if (k == "--block") a.blocks = ints();
    else if (k == "--arrival-frac") a.arrival_frac = std::atof(val().c_str());
    else if (k == "--quantum-ms") a.quantum_ms = std::atof(val().c_str());
    else if (k == "--iters-scale") a.iters_scale = std::atof(val().c_str());
    else if (k == "--strategies") a.strategies = split(val());
    else if (k == "--oracle") a.oracle = true;
    else if (k == "--outdir") a.outdir = val();
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(1); }
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  Args args = parse(argc, argv);
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s | budget %d MiB | sizes:", prop.name, args.budget_mb);
  for (int s : args.sizes) std::printf(" %d", s);
  std::printf(" x%d | quantum %.1f ms | predictor: %s\n", args.samples, args.quantum_ms,
              args.oracle ? "oracle (measured solo)" : "calibrated model");
  for (int s : args.sizes)
    if (s > args.budget_mb) { std::fprintf(stderr, "size %d MiB exceeds the budget\n", s); return 1; }

  float filt[25];
  for (auto& f : filt) f = 1.0f / 25.0f;
  CUDA_CHECK(cudaMemcpyToSymbol(c_filt, filt, sizeof(filt)));

  Arena arena((size_t)args.budget_mb * MiB);

  // Jobs: kernel types cycle so each size sees two different kernels.
  std::vector<Job> jobs;
  for (size_t si = 0; si < args.sizes.size(); ++si)
    for (int s = 0; s < args.samples; ++s)
      jobs.push_back(make_job((Kind)((si + 2 * s) % 4), args.sizes[si], args.iters_scale));
  const size_t NJ = jobs.size();
  std::vector<cudaStream_t> streams(NJ + 1);
  for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  std::filesystem::create_directories(args.outdir);
  FILE* fj = std::fopen((args.outdir + "/jobs.csv").c_str(), "w");
  FILE* fsum = std::fopen((args.outdir + "/summary.csv").c_str(), "w");
  FILE* fcal = std::fopen((args.outdir + "/calibration.csv").c_str(), "w");
  if (!fj || !fsum || !fcal) { std::fprintf(stderr, "cannot write to %s\n", args.outdir.c_str()); return 1; }
  std::fprintf(fj, "block,strategy,job_id,kernel,size_mb,arrival_s,start_s,end_s,wait_s,turnaround_s,solo_s,pred_s,slowdown\n");
  std::fprintf(fsum, "block,strategy,makespan_s,mean_wait_s,mean_turnaround_s,max_turnaround_s,mean_slowdown,max_slowdown\n");
  std::fprintf(fcal, "block,job_id,kernel,size_mb,slices,pred_s,solo_s,err_pct\n");

  bool arrivals_set = false;
  for (int block : args.blocks) {
    std::printf("\n=== block size %d ===\n", block);

    // --- calibrate the runtime model: 1 pass at three sizes per kernel ---
    // Time of a job = fixed (memset, startup; ~ proportional to its footprint)
    //               + iters * (a * work + b * slices_per_pass).
    // Two iteration counts per size separate the fixed part from the per-pass part.
    Model model[4];
    double fixed_per_mb[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
      std::vector<std::array<double, 3>> pts;
      double fixed_sum = 0;
      int fixed_n = 0;
      const int hi = (k == MATMUL) ? 2 : 6;
      const int reps = (k == MATMUL) ? 1 : 2;
      for (int mb : {16, 64, 160}) {
        if (mb > args.budget_mb) continue;
        Job cj = make_job((Kind)k, mb, 0.0);  // iters = 1
        double t1 = 1e30, th = 1e30;
        for (int rep = 0; rep < reps; ++rep) t1 = std::min(t1, solo_time(cj, block, arena, streams[NJ]));
        cj.iters = hi; cj.total = (size_t)hi * cj.spi;
        for (int rep = 0; rep < reps; ++rep) th = std::min(th, solo_time(cj, block, arena, streams[NJ]));
        double pass = std::max((th - t1) / (hi - 1), 1e-7);
        pts.push_back({cj.work, (double)cj.spi, pass});
        fixed_sum += std::max(t1 - pass, 0.0) / (cj.alloc_bytes / (double)MiB);
        ++fixed_n;
      }
      model[k] = fit(pts);
      fixed_per_mb[k] = fixed_sum / std::max(fixed_n, 1);
    }

    // --- predictions and measured solo times for the real jobs ---
    double sum_solo = 0, mape = 0;
    for (auto& j : jobs) {
      j.pred_s = fixed_per_mb[j.kind] * (j.alloc_bytes / (double)MiB) +
                 j.iters * (model[j.kind].a * j.work + model[j.kind].b * j.spi);
      double best = 1e30;
      for (int rep = 0; rep < 2; ++rep) best = std::min(best, solo_time(j, block, arena, streams[NJ]));
      j.solo_s = best;
      sum_solo += j.solo_s;
      mape += std::fabs(j.pred_s - j.solo_s) / j.solo_s;
    }
    std::printf("sum of solo times: %.2f s | predictor MAPE: %.1f%%\n", sum_solo, 100.0 * mape / NJ);

    // --- random arrivals (generated once so all block sizes share them) ---
    if (!arrivals_set) {
      std::mt19937 rng(args.seed);
      std::uniform_real_distribution<double> U(0.0, args.arrival_frac * sum_solo);
      for (auto& j : jobs) j.arrival = U(rng);
      std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.arrival < b.arrival; });
      for (size_t i = 0; i < NJ; ++i) jobs[i].id = (int)i;
      arrivals_set = true;
      std::printf("arrival window: %.2f s\n", args.arrival_frac * sum_solo);
    }
    for (auto& j : jobs)
      std::fprintf(fcal, "%d,%d,%s,%d,%zu,%.5f,%.5f,%.1f\n", block, j.id, kKindName[j.kind], j.size_mb,
                   j.total, j.pred_s, j.solo_s, 100.0 * (j.pred_s - j.solo_s) / j.solo_s);
    std::fflush(fcal);

    // --- run each strategy ---
    for (const auto& name : args.strategies) {
      int si = -1;
      for (int i = 0; i < 5; ++i) if (name == kStratName[i]) si = i;
      if (si < 0) { std::fprintf(stderr, "unknown strategy %s\n", name.c_str()); return 1; }
      Result r = run_strategy((Strategy)si, block, jobs, arena, streams, args.quantum_ms, args.oracle);

      double wait = 0, turn = 0, maxturn = 0, sd = 0, maxsd = 0;
      for (auto& j : jobs) {
        double w = r.start[j.id] - j.arrival, tt = r.end[j.id] - j.arrival, s = tt / j.solo_s;
        wait += w; turn += tt; sd += s;
        maxturn = std::max(maxturn, tt); maxsd = std::max(maxsd, s);
        std::fprintf(fj, "%d,%s,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.3f\n", block, name.c_str(),
                     j.id, kKindName[j.kind], j.size_mb, j.arrival, r.start[j.id], r.end[j.id], w, tt,
                     j.solo_s, j.pred_s, s);
      }
      std::fprintf(fsum, "%d,%s,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f\n", block, name.c_str(), r.makespan,
                   wait / NJ, turn / NJ, maxturn, sd / NJ, maxsd);
      std::fflush(fj);
      std::fflush(fsum);
      std::printf("%-12s makespan %7.3f s | mean wait %7.3f | mean turnaround %7.3f | mean slowdown %6.2f | max %7.2f\n",
                  name.c_str(), r.makespan, wait / NJ, turn / NJ, sd / NJ, maxsd);
    }
  }
  std::fclose(fj); std::fclose(fsum); std::fclose(fcal);
  std::printf("\nwrote %s/{jobs,summary,calibration}.csv\n", args.outdir.c_str());
  return 0;
}
