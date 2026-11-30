#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "common.cuh"

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void k_vecadd(const float* a, const float* b, float* c, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

// Grid-stride sum; blockDim.x must be a power of two. Dynamic smem = blockDim.x floats.
__global__ void k_reduce(const float* in, float* out, size_t n) {
  extern __shared__ float sh[];
  float s = 0.f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    s += in[i];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (unsigned o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

// Naive matmul, one thread per output element (flattened 1D index).
__global__ void k_matmul(const float* A, const float* B, float* C, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * N) return;
  int r = idx / N, c = idx % N;
  float acc = 0.f;
  for (int k = 0; k < N; ++k) acc += A[r * N + k] * B[k * N + c];
  C[idx] = acc;
}

// 5x5 convolution, clamp-to-edge, filter in constant memory.
__constant__ float c_filt[25];

__global__ void k_conv(const float* in, float* out, int W, int H) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= W * H) return;
  int x = idx % W, y = idx / W;
  float acc = 0.f;
  for (int dy = -2; dy <= 2; ++dy) {
    int yy = min(max(y + dy, 0), H - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int xx = min(max(x + dx, 0), W - 1);
      acc += in[yy * W + xx] * c_filt[(dy + 2) * 5 + (dx + 2)];
    }
  }
  out[idx] = acc;
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
namespace {

float hash_val(size_t i) {  // deterministic pseudo-random value in [0,1)
  uint32_t h = (uint32_t)i * 2654435761u;
  return (float)((h >> 8) & 0xFFFFu) / 65536.0f;
}

struct DevBuf {
  float* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) {
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(float)));
  }
  ~DevBuf() { cudaFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

void upload(DevBuf& d, const std::vector<float>& h) {
  CUDA_CHECK(cudaMemcpy(d.p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}
std::vector<float> download(const DevBuf& d) {
  std::vector<float> h(d.n);
  CUDA_CHECK(cudaMemcpy(h.data(), d.p, d.n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

std::vector<float> make_input(size_t n, size_t salt) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = hash_val(i + salt * 7919u);
  return v;
}

struct DynSmem {  // plain functor (a lambda triggers nvcc constexpr warnings)
  size_t per_thread;
  size_t operator()(int block) const { return (size_t)block * per_thread; }
};

template <class T>
KernelInfo query_info(T* kernel, size_t dyn_per_thread) {
  cudaFuncAttributes a;
  CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
  int min_grid = 0, blk = 0;
  CUDA_CHECK(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
      &min_grid, &blk, kernel, DynSmem{dyn_per_thread}));
  return KernelInfo{a.numRegs, (int)a.sharedSizeBytes, (int)dyn_per_thread, blk};
}

template <class T>
int max_blocks_per_sm(T* kernel, int block, size_t dyn_bytes) {
  int n = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, block, dyn_bytes));
  return n;
}

bool close_rel(double got, double want, double tol) {
  return std::fabs(got - want) <= tol * std::max(1.0, std::fabs(want));
}

int level_check(int level) {
  if (level < 0 || level > 2) {
    std::fprintf(stderr, "size level must be 0, 1 or 2\n");
    std::exit(1);
  }
  return level;
}

// ---------------------------------------------------------------------------
class VecAdd : public Workload {
  size_t n_;
  std::vector<float> ha_, hb_;
  DevBuf a_, b_, c_;

 public:
  explicit VecAdd(int level)
      : n_((size_t)1 << (20 + 2 * level_check(level))),
        ha_(make_input(n_, 1)), hb_(make_input(n_, 2)), a_(n_), b_(n_), c_(n_) {
    upload(a_, ha_);
    upload(b_, hb_);
  }
  std::string name() const override { return "vecadd"; }
  std::string sizeDesc() const override { return "n=" + std::to_string(n_); }
  void launch(cudaStream_t s, int block) override {
    size_t grid = (n_ + block - 1) / block;
    k_vecadd<<<(unsigned)grid, block, 0, s>>>(a_.p, b_.p, c_.p, n_);
  }
  bool verify() override {
    auto c = download(c_);
    for (size_t i = 0; i < n_; ++i)
      if (c[i] != ha_[i] + hb_[i]) return false;
    return true;
  }
  double flops() const override { return (double)n_; }
  double bytes() const override { return 12.0 * n_; }
  KernelInfo info() override { return query_info(k_vecadd, 0); }
  int maxBlocksPerSM(int block) override { return max_blocks_per_sm(k_vecadd, block, 0); }
};

// ---------------------------------------------------------------------------
class Reduce : public Workload {
  size_t n_;
  std::vector<float> h_;
  DevBuf in_, out_;

 public:
  explicit Reduce(int level)
      : n_((size_t)1 << (20 + 2 * level_check(level))), h_(make_input(n_, 3)),
        in_(n_), out_(1) {
    upload(in_, h_);
  }
  std::string name() const override { return "reduce"; }
  std::string sizeDesc() const override { return "n=" + std::to_string(n_); }
  void launch(cudaStream_t s, int block) override {
    if (block & (block - 1)) {
      std::fprintf(stderr, "reduce needs a power-of-two block size\n");
      std::exit(1);
    }
    size_t per_block = (size_t)block * 4;
    size_t grid = std::min<size_t>((n_ + per_block - 1) / per_block, 2048);
    grid = std::max<size_t>(grid, 1);
    CUDA_CHECK(cudaMemsetAsync(out_.p, 0, sizeof(float), s));
    k_reduce<<<(unsigned)grid, block, block * sizeof(float), s>>>(in_.p, out_.p, n_);
  }
  bool verify() override {
    double want = 0;
    for (float v : h_) want += v;
    double got = download(out_)[0];
    return close_rel(got, want, 5e-3);
  }
  double flops() const override { return (double)n_; }
  double bytes() const override { return 4.0 * n_; }
  KernelInfo info() override { return query_info(k_reduce, sizeof(float)); }
  int maxBlocksPerSM(int block) override {
    return max_blocks_per_sm(k_reduce, block, (size_t)block * sizeof(float));
  }
};

// ---------------------------------------------------------------------------
class MatMul : public Workload {
  int N_;
  std::vector<float> ha_, hb_;
  DevBuf a_, b_, c_;
  static int dim(int level) { return 512 + 512 * level_check(level); }  // 512,1024,1536

 public:
  explicit MatMul(int level)
      : N_(dim(level)), ha_(make_input((size_t)N_ * N_, 4)),
        hb_(make_input((size_t)N_ * N_, 5)), a_((size_t)N_ * N_), b_((size_t)N_ * N_),
        c_((size_t)N_ * N_) {
    upload(a_, ha_);
    upload(b_, hb_);
  }
  std::string name() const override { return "matmul"; }
  std::string sizeDesc() const override { return "N=" + std::to_string(N_); }
  void launch(cudaStream_t s, int block) override {
    int total = N_ * N_;
    int grid = (total + block - 1) / block;
    k_matmul<<<grid, block, 0, s>>>(a_.p, b_.p, c_.p, N_);
  }
  bool verify() override {
    auto c = download(c_);
    for (int r = 0; r < N_; ++r)
      for (int col = 0; col < N_; ++col) {
        double want = 0;
        for (int k = 0; k < N_; ++k)
          want += (double)ha_[(size_t)r * N_ + k] * hb_[(size_t)k * N_ + col];
        if (!close_rel(c[(size_t)r * N_ + col], want, 1e-3)) return false;
      }
    return true;
  }
  double flops() const override { return 2.0 * N_ * N_ * N_; }
  double bytes() const override { return 12.0 * N_ * N_; }
  KernelInfo info() override { return query_info(k_matmul, 0); }
  int maxBlocksPerSM(int block) override { return max_blocks_per_sm(k_matmul, block, 0); }
};

// ---------------------------------------------------------------------------
class Conv : public Workload {
  int W_;
  std::vector<float> hin_, hf_;
  DevBuf in_, out_;
  static int dim(int level) { return 1024 << level_check(level); }  // 1024,2048,4096

 public:
  explicit Conv(int level)
      : W_(dim(level)), hin_(make_input((size_t)W_ * W_, 6)), hf_(25),
        in_((size_t)W_ * W_), out_((size_t)W_ * W_) {
    float sum = 0;
    for (int i = 0; i < 25; ++i) { hf_[i] = 0.5f + hash_val(i + 100); sum += hf_[i]; }
    for (auto& v : hf_) v /= sum;
    CUDA_CHECK(cudaMemcpyToSymbol(c_filt, hf_.data(), 25 * sizeof(float)));
    upload(in_, hin_);
  }
  std::string name() const override { return "conv"; }
  std::string sizeDesc() const override { return "W=H=" + std::to_string(W_); }
  void launch(cudaStream_t s, int block) override {
    int total = W_ * W_;
    int grid = (total + block - 1) / block;
    k_conv<<<grid, block, 0, s>>>(in_.p, out_.p, W_, W_);
  }
  bool verify() override {
    auto out = download(out_);
    for (int y = 0; y < W_; ++y)
      for (int x = 0; x < W_; ++x) {
        double want = 0;
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx) {
            int yy = std::min(std::max(y + dy, 0), W_ - 1);
            int xx = std::min(std::max(x + dx, 0), W_ - 1);
            want += (double)hin_[(size_t)yy * W_ + xx] * hf_[(dy + 2) * 5 + (dx + 2)];
          }
        if (!close_rel(out[(size_t)y * W_ + x], want, 1e-4)) return false;
      }
    return true;
  }
  double flops() const override { return 50.0 * W_ * W_; }
  double bytes() const override { return 8.0 * W_ * W_; }
  KernelInfo info() override { return query_info(k_conv, 0); }
  int maxBlocksPerSM(int block) override { return max_blocks_per_sm(k_conv, block, 0); }
};

}  // namespace

const std::vector<std::string>& workload_names() {
  static const std::vector<std::string> names = {"vecadd", "reduce", "matmul", "conv"};
  return names;
}

std::unique_ptr<Workload> make_workload(const std::string& name, int level) {
  if (name == "vecadd") return std::make_unique<VecAdd>(level);
  if (name == "reduce") return std::make_unique<Reduce>(level);
  if (name == "matmul") return std::make_unique<MatMul>(level);
  if (name == "conv") return std::make_unique<Conv>(level);
  std::fprintf(stderr, "unknown workload '%s'\n", name.c_str());
  std::exit(1);
}
