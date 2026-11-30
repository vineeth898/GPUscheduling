// Sweep harness: solo timings, kernel features, and concurrent pair timings.
//
//   sweep --verify                       correctness check of every kernel vs CPU
//   sweep [--reps 20] [--warmup 3] [--outdir data] [--levels 0,1,2] [--blocks 64,128,256,512]
//
// Outputs (CSV, in --outdir):
//   features.csv  per (kernel,size): regs, smem, occupancy-API block, flops, bytes
//   solo.csv      per (kernel,size,block): median solo time, occupancy
//   pairs.csv     per (kernel_a,kernel_b,size,block_a,block_b): median concurrent
//                 makespan (two streams) and serial time (one stream)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "common.cuh"
#include "kernels.cuh"

struct Args {
  int reps = 20;
  int warmup = 3;
  std::string outdir = "data";
  bool verify = false;
  std::vector<int> levels{0, 1, 2};
  std::vector<int> blocks{64, 128, 256, 512};
};

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  std::string t(s);
  size_t pos = 0;
  while (pos <= t.size()) {
    size_t c = t.find(',', pos);
    if (c == std::string::npos) c = t.size();
    if (c > pos) v.push_back(std::atoi(t.substr(pos, c - pos).c_str()));
    pos = c + 1;
  }
  return v;
}

static Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (k == "--verify") a.verify = true;
    else if (k == "--reps") a.reps = std::atoi(next());
    else if (k == "--warmup") a.warmup = std::atoi(next());
    else if (k == "--outdir") a.outdir = next();
    else if (k == "--levels") a.levels = parse_list(next());
    else if (k == "--blocks") a.blocks = parse_list(next());
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(1); }
  }
  return a;
}

struct Ctx {
  cudaStream_t sA, sB, sMain;
  cudaEvent_t e0, e1, eA, eB;
};

static double median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static double time_solo(Ctx& c, Workload& w, int block, int reps, int warmup) {
  std::vector<float> t;
  for (int r = 0; r < warmup + reps; ++r) {
    CUDA_CHECK(cudaEventRecord(c.e0, c.sA));
    w.launch(c.sA, block);
    CUDA_CHECK(cudaEventRecord(c.e1, c.sA));
    CUDA_CHECK(cudaEventSynchronize(c.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    if (r >= warmup) t.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  return median(t);
}

// Makespan of A (stream sA) and B (stream sB) launched together, and the time
// to run A then B back-to-back on one stream.
static void time_pair(Ctx& c, Workload& a, Workload& b, int ba, int bb, int reps,
                      int warmup, double& conc_ms, double& serial_ms) {
  std::vector<float> tc, ts;
  for (int r = 0; r < warmup + reps; ++r) {
    float ms = 0;
    // Concurrent: both streams wait on a common start event.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(c.e0, c.sMain));
    CUDA_CHECK(cudaStreamWaitEvent(c.sA, c.e0, 0));
    CUDA_CHECK(cudaStreamWaitEvent(c.sB, c.e0, 0));
    a.launch(c.sA, ba);
    b.launch(c.sB, bb);
    CUDA_CHECK(cudaEventRecord(c.eA, c.sA));
    CUDA_CHECK(cudaEventRecord(c.eB, c.sB));
    CUDA_CHECK(cudaStreamWaitEvent(c.sMain, c.eA, 0));
    CUDA_CHECK(cudaStreamWaitEvent(c.sMain, c.eB, 0));
    CUDA_CHECK(cudaEventRecord(c.e1, c.sMain));
    CUDA_CHECK(cudaEventSynchronize(c.e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    if (r >= warmup) tc.push_back(ms);

    // Serial: same kernels, one stream.
    CUDA_CHECK(cudaEventRecord(c.e0, c.sA));
    a.launch(c.sA, ba);
    b.launch(c.sA, bb);
    CUDA_CHECK(cudaEventRecord(c.e1, c.sA));
    CUDA_CHECK(cudaEventSynchronize(c.e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    if (r >= warmup) ts.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  conc_ms = median(tc);
  serial_ms = median(ts);
}

static int run_verify(const Args& args) {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  int failures = 0;
  for (const auto& name : workload_names()) {
    auto w = make_workload(name, 0);
    for (int block : args.blocks) {
      w->launch(s, block);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaGetLastError());
      bool ok = w->verify();
      std::printf("%-8s %-10s block=%-4d %s\n", name.c_str(), w->sizeDesc().c_str(),
                  block, ok ? "PASS" : "FAIL");
      if (!ok) ++failures;
    }
  }
  CUDA_CHECK(cudaStreamDestroy(s));
  return failures ? 1 : 0;
}

int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s (cc %d.%d, %d SMs, %d max threads/SM)\n", prop.name,
              prop.major, prop.minor, prop.multiProcessorCount,
              prop.maxThreadsPerMultiProcessor);

  if (args.verify) return run_verify(args);

  std::filesystem::create_directories(args.outdir);
  std::string d = args.outdir + "/";
  FILE* ff = std::fopen((d + "features.csv").c_str(), "w");
  FILE* fs = std::fopen((d + "solo.csv").c_str(), "w");
  FILE* fp = std::fopen((d + "pairs.csv").c_str(), "w");
  if (!ff || !fs || !fp) { std::fprintf(stderr, "cannot open output files in %s\n", d.c_str()); return 1; }
  std::fprintf(ff, "kernel,size,size_desc,regs,static_smem,dyn_smem_per_thread,occ_block,flops,bytes,arith_intensity\n");
  std::fprintf(fs, "kernel,size,block,time_ms,max_blocks_per_sm,occ_frac\n");
  std::fprintf(fp, "kernel_a,kernel_b,size,block_a,block_b,concurrent_ms,serial_ms,speedup\n");

  Ctx c;
  CUDA_CHECK(cudaStreamCreateWithFlags(&c.sA, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&c.sB, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&c.sMain, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreate(&c.e0));
  CUDA_CHECK(cudaEventCreate(&c.e1));
  CUDA_CHECK(cudaEventCreate(&c.eA));
  CUDA_CHECK(cudaEventCreate(&c.eB));

  const auto& names = workload_names();
  for (int level : args.levels) {
    std::vector<std::unique_ptr<Workload>> ws;
    for (const auto& n : names) ws.push_back(make_workload(n, level));

    for (auto& w : ws) {
      KernelInfo ki = w->info();
      std::fprintf(ff, "%s,%d,%s,%d,%d,%d,%d,%.0f,%.0f,%.4f\n", w->name().c_str(), level,
                   w->sizeDesc().c_str(), ki.regs, ki.static_smem, ki.dyn_smem_per_thread,
                   ki.occ_block, w->flops(), w->bytes(), w->flops() / w->bytes());
      for (int block : args.blocks) {
        double ms = time_solo(c, *w, block, args.reps, args.warmup);
        int mbs = w->maxBlocksPerSM(block);
        double occ = (double)mbs * block / prop.maxThreadsPerMultiProcessor;
        std::fprintf(fs, "%s,%d,%d,%.5f,%d,%.4f\n", w->name().c_str(), level, block, ms, mbs, occ);
      }
      std::fflush(ff);
      std::fflush(fs);
      std::fprintf(stderr, "[level %d] solo done: %s (%s)\n", level, w->name().c_str(),
                   w->sizeDesc().c_str());
    }

    for (size_t i = 0; i < ws.size(); ++i)
      for (size_t j = i + 1; j < ws.size(); ++j) {
        for (int ba : args.blocks)
          for (int bb : args.blocks) {
            double conc = 0, ser = 0;
            time_pair(c, *ws[i], *ws[j], ba, bb, args.reps, args.warmup, conc, ser);
            std::fprintf(fp, "%s,%s,%d,%d,%d,%.5f,%.5f,%.4f\n", ws[i]->name().c_str(),
                         ws[j]->name().c_str(), level, ba, bb, conc, ser, ser / conc);
            std::fflush(fp);
          }
        std::fprintf(stderr, "[level %d] pair done: %s + %s\n", level,
                     ws[i]->name().c_str(), ws[j]->name().c_str());
      }
  }

  std::fclose(ff);
  std::fclose(fs);
  std::fclose(fp);
  std::printf("wrote %sfeatures.csv, solo.csv, pairs.csv\n", d.c_str());
  return 0;
}
