// Opt-in SYMGS experiment, private to ComputeSYMGS.cpp. The matrix remains in
// its original ELL layout; only a signed byte per 128-row tile is retained.
#ifndef HPCG_BACKWARD_TDM_EXPERIMENT_HPP
#define HPCG_BACKWARD_TDM_EXPERIMENT_HPP

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if (defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx12_5_generic__)) && \
    __has_include(<hip/amd_detail/amd_gfx1250_TDM.h>) && \
    __has_builtin(__builtin_amdgcn_tensor_load_to_lds) && __has_builtin(__builtin_amdgcn_s_wait_tensorcnt)
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#define HPCG_BWD_TDM_DEVICE
#endif

namespace bwd_experiment {
constexpr int tile_rows = 128;
constexpr int width = 27;
constexpr int min_slots = 8;
enum class Sweep { post, zero, keep };
enum class Mode { off, stats, direct128, tdm };

static Mode requested_mode()
{
    const char* s = std::getenv("HPCG_BWD_TDM");
    if(s && std::strcmp(s, "stats") == 0) return Mode::stats;
    if(s && std::strcmp(s, "direct128") == 0) return Mode::direct128;
    if(s && std::strcmp(s, "tdm") == 0) return Mode::tdm;
    return Mode::off;
}

__device__ __constant__ bool compiled_for_device =
#ifdef HPCG_BWD_TDM_DEVICE
    sizeof(index_int_t) == 4;
#else
    false;
#endif

static int tile_count(int rows)
{
    return rows ? (rows - 1) / tile_rows + 1 : 0;
}

__global__ __launch_bounds__(tile_rows)
void classify(int n, int offset, const index_int_t* diag, signed char* tags)
{
    const int first = blockIdx.x * tile_rows;
    const int lane = threadIdx.x;
    const int d = diag[offset + first];
    const bool same = lane >= n - first || diag[offset + first + lane] == d;
    const bool uniform = __syncthreads_and(same);
    if(!lane) tags[blockIdx.x] = uniform && d >= 0 && d < width ? d : -1;
}

// Setup after upper_len/upper_keep are final. Coverage denominators are
// visited upper slots (including masked padding), not 27 entries per row.
// The two family totals describe one visit; mg_* weights those visits as
// ComputeMG does. Both exclude generic/full-row sweeps and halo corrections.
static void setup(SparseMatrix& A)
{
    const Mode mode = requested_mode();
    if(mode == Mode::off || A.ell_width != width || !A.upper_len ||
       A.localNumberOfRows <= 0 || A.localNumberOfRows > INT_MAX) return;

    if(mode == Mode::tdm)
    {
        bool available = false;
        if(ArchStartsWith("gfx1250"))
            HIP_CHECK(hipMemcpyFromSymbol(&available, HIP_SYMBOL(compiled_for_device), sizeof(available)));
        if(!available)
        {
            std::fprintf(stderr, "HPCG_BWD_TDM rank=%d mode=tdm dispatch=stock reason=no_device_tdm\n",
                         A.geom->rank);
            return;
        }
    }

    std::vector<int> start(A.nblocks + 1, 0);
    for(int i = 0; i < A.nblocks; ++i)
        start[i + 1] = start[i] + tile_count(A.sizes[i]);
    if(!start.back()) return;

    signed char* tags = nullptr;
    HIP_CHECK(deviceMalloc(reinterpret_cast<void**>(&tags), start.back() * sizeof(*tags)));
    for(int i = 0; i < A.nblocks; ++i)
    {
        const int tiles = start[i + 1] - start[i];
        if(tiles)
            classify<<<tiles, tile_rows>>>(A.sizes[i], A.offsets[i], A.diag_idx, tags + start[i]);
    }
    HIP_CHECK(hipGetLastError());
    std::vector<signed char> host_tags(start.back());
    HIP_CHECK(hipMemcpy(host_tags.data(), tags, host_tags.size() * sizeof(*tags), hipMemcpyDeviceToHost));

    const bool zero_branchfree = BranchFreeRows() && A.lower_len;
    bool any = false;
    long long post_slots = 0, post_eligible = 0, zero_slots = 0, zero_eligible = 0;
    int total_rows = 0, total_tiles = 0, eligible_rows = 0, eligible_tiles = 0;
    for(int i = 0; i < A.nblocks; ++i)
    {
        const int k = A.upper_len[i], n = A.sizes[i], tiles = start[i + 1] - start[i];
        const bool post = resumes_lower_sum(i, A);
        const bool zero = zero_branchfree && i <= A.ublocks && k > 0;
        const int keep = keeps_upper_sum(i, A) ? A.upper_keep[i] : 0;
        const bool candidate = (post || zero) && n >= SYMGS_SMALL_COLOR && k >= min_slots;
        int uniform = 0, rect_tiles = 0, rect_rows = 0;
        for(int t = 0; t < tiles; ++t)
        {
            const int d = host_tags[start[i] + t];
            if(d < 0) continue;
            ++uniform;
            if(k <= 0 || d + k >= width) continue;
            ++rect_tiles;
            rect_rows += std::min(tile_rows, n - t * tile_rows);
        }
        const int et = candidate ? rect_tiles : 0, er = candidate ? rect_rows : 0;
        const long long slots = static_cast<long long>(n) * std::max(k, 0);
        const long long es = static_cast<long long>(er) * std::max(k, 0);
        std::fprintf(stderr, "HPCG_BWD_TDM rank=%d dims=%lldx%lldx%lld color=%d k=%d keep=%d "
                     "post=%d zero=%d tiles=%d uniform_tiles=%d rect_tiles=%d eligible_tiles=%d "
                     "rows=%d rect_rows=%d eligible_rows=%d upper_slots=%lld eligible_slots=%lld\n",
                     A.geom->rank, A.geom->nx, A.geom->ny, A.geom->nz, i, k, keep,
                     int(post), int(zero), tiles, uniform, rect_tiles, et, n, rect_rows, er, slots, es);
        total_rows += n; total_tiles += tiles; eligible_rows += er; eligible_tiles += et;
        if(post) { post_slots += slots; post_eligible += es; }
        if(zero) { zero_slots += slots; zero_eligible += es; }
        if(!et) start[i] = -1; // no rectangular work in this color: leave its stock launch alone
        any |= et != 0;
    }
    const char* dispatch = !any || mode == Mode::stats ? "stock" :
                           mode == Mode::tdm ? "tdm" : "direct128";
    // ComputeMG always calls ZeroGuess once, even at the coarsest level.
    // Additional pre-smoothing steps, if any, use the same path as post steps.
    const int full_visits = A.mgData ? std::max(A.mgData->numberOfPresmootherSteps - 1, 0)
                                      + A.mgData->numberOfPostsmootherSteps : 0;
    std::fprintf(stderr, "HPCG_BWD_TDM rank=%d dims=%lldx%lldx%lld level_total dispatch=%s "
                 "tiles=%d eligible_tiles=%d rows=%d eligible_rows=%d post_slots=%lld "
                 "post_eligible_slots=%lld zero_slots=%lld zero_eligible_slots=%lld "
                 "mg_full_visits=%d mg_branchfree_slots=%lld mg_eligible_slots=%lld\n",
                 A.geom->rank, A.geom->nx, A.geom->ny, A.geom->nz, dispatch,
                 total_tiles, eligible_tiles, total_rows, eligible_rows,
                 post_slots, post_eligible, zero_slots, zero_eligible, full_visits,
                 zero_slots + full_visits * post_slots, zero_eligible + full_visits * post_eligible);
    if(any && mode != Mode::stats)
        A.optimizationData = new BackwardTilePlan{tags, mode == Mode::tdm, std::move(start)};
    else
        HIP_CHECK(deviceFree(tags));
}

#ifdef HPCG_BWD_TDM_DEVICE
// Same two-dimensional descriptor as interior SpMV. Both global and LDS
// planes start at the upper slot, FP64 is moved as two uninterpreted DWORDs.
template <typename T>
__device__ __forceinline__ void copy_rectangle(T* dst, const T* src, unsigned m, unsigned rows, unsigned k)
{
    constexpr unsigned words = sizeof(T) / sizeof(uint32_t);
    gfx1250_TDM_GROUP0 addr{};
    addr.globalAddr(reinterpret_cast<uintptr_t>(src));
    addr.ldsAddr(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)));
    gfx1250_TDM_GROUP1 shape{};
    shape.dataSize(2);
    shape.tensorDim0(rows * words);
    shape.tileDim0(rows * words);
    shape.tensorDim1(k);
    shape.tileDim1(k);
    shape.m_tensor_dim0_stride_lo = m * words; // fits since m <= INT_MAX
    const __hip_uint32x4 z4{};
    const __hip_uint32x8 z8{};
    __builtin_amdgcn_tensor_load_to_lds(addr.m_bitfield, shape.m_bitfield, z4, z4, z8, 0);
}
#endif

template <bool LDS, typename T>
__device__ __forceinline__ T slot_load(const T* p)
{
    if constexpr(LDS) return *p;
    else return __builtin_nontemporal_load(p);
}

template <Sweep S, bool LDS>
__device__ __forceinline__ index_int_t accumulate(const index_int_t* col, const double* val,
                                                  int p, int pitch, int row, int offset, int m,
                                                  const double* x, double& sum)
{
    const size_t idx = size_t(p) * pitch;
    const int c = slot_load<LDS>(col + idx);
    const double v = slot_load<LDS>(val + idx);
    const bool valid = S == Sweep::post ? c >= 0 : c >= offset && c < m;
    const double prod = fma(-v, x[valid ? c : row], sum);
    sum = valid ? prod : sum;
    return c;
}

template <Sweep S, bool LDS>
__device__ __forceinline__ void sweep_row(const index_int_t* col, const double* val, int pitch,
                                         int row, int offset, int m, int k, int keep, int first_changed,
                                         const double* diagonal, const double* inv, double* sums, double* x)
{
    double sum;
    int p = 0;
    if constexpr(S == Sweep::post)
        sum = __builtin_nontemporal_load(sums + row);
    else if constexpr(S == Sweep::keep)
    {
        double kept = 0.0;
        int last = -1;
#pragma unroll
        for(; p < keep; ++p)
            last = accumulate<S, LDS>(col, val, p, pitch, row, offset, m, x, kept);
        const bool unchanged = last >= offset && last < first_changed;
        __builtin_nontemporal_store(bits_sum(unchanged ? sum_bits(kept) : SYMGS_NO_KEPT_SUM), sums + row);
        sum = fma(x[row], __builtin_nontemporal_load(diagonal), kept);
    }
    else
        sum = x[row] * __builtin_nontemporal_load(diagonal);
#pragma unroll
    for(; p < k; ++p)
        accumulate<S, LDS>(col, val, p, pitch, row, offset, m, x, sum);
    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv + row), x + row);
}

// One workgroup per color-local tile. Both controls take exactly the same
// per-row masking and arithmetic paths; only the source of the ELL planes
// changes. No template cross product over lengths, kept lengths and colors.
template <Sweep S, bool TDM, int K = -1, int KEEP = -1, bool PIPE = false>
__global__ __launch_bounds__(tile_rows)
void backward128(int m, int n, int offset, int k, int keep, int first_changed,
                 const signed char* __restrict__ tags, const index_int_t* __restrict__ diag_idx,
                 const index_int_t* __restrict__ col, const double* __restrict__ val,
                 const double* __restrict__ inv, double* __restrict__ sums, double* __restrict__ x)
{
    if constexpr(K > 0) { k = K; keep = KEEP; }
    const int gid = blockIdx.x * tile_rows;
    const int first = offset + gid, rows = min(tile_rows, n - gid), lane = threadIdx.x;
    const int tag = tags[blockIdx.x];
#ifdef HPCG_BWD_TDM_DEVICE
    if constexpr(TDM)
    {
        if(tag >= 0 && tag + k < width)
        {
            extern __shared__ __align__(128) double bwd_tile_lds[];
            if constexpr(PIPE)
            {
                constexpr int slots = 8, panels = (K + slots - 1) / slots;
                static_assert(K >= slots && (S != Sweep::keep || (KEEP > 0 && KEEP < K)));
                const int row = first + lane;
                const size_t diagonal = size_t(tag) * m + first;
                double* sv = bwd_tile_lds;
                auto* sc = reinterpret_cast<index_int_t*>(sv + 2 * slots * tile_rows);
                const bool producer = __builtin_amdgcn_readfirstlane(threadIdx.x) == 0;
                if(producer) {
                    copy_rectangle(sv, val + diagonal + m, m, rows, slots);
                    copy_rectangle(sc, col + diagonal + m, m, rows, slots);
                }
                double sum = 0, diagval = 0;
                if(lane < rows) {
                    if constexpr(S == Sweep::post) sum = __builtin_nontemporal_load(sums + row);
                    else {
                        diagval = __builtin_nontemporal_load(val + diagonal + lane);
                        if constexpr(S == Sweep::zero) sum = x[row] * diagval;
                    }
                }
#pragma unroll
                for(int p = 0; p < panels; ++p) {
                    __builtin_amdgcn_s_wait_tensorcnt(0);
                    __syncthreads();
                    if(p + 1 < panels && producer) {
                        const int count = min(slots, K - (p + 1) * slots);
                        const int next = ((p + 1) % 2) * slots * tile_rows;
                        const size_t g = diagonal + size_t(1 + (p + 1) * slots) * m;
                        copy_rectangle(sv + next, val + g, m, rows, count);
                        copy_rectangle(sc + next, col + g, m, rows, count);
                    }
                    if(lane < rows) {
                        const int base = (p % 2) * slots * tile_rows + lane;
#pragma unroll
                        for(int s = 0; s < slots; ++s) {
                            if(p * slots + s < K) {
                                const int c = accumulate<S, true>(sc + base, sv + base, s, rows,
                                                                   row, offset, m, x, sum);
                                if constexpr(S == Sweep::keep) {
                                    if(p * slots + s + 1 == KEEP) {
                                        const bool ok = c >= offset && c < first_changed;
                                        __builtin_nontemporal_store(bits_sum(ok ? sum_bits(sum) : SYMGS_NO_KEPT_SUM), sums + row);
                                        sum = fma(x[row], diagval, sum);
                                    }
                                }
                            }
                        }
                    }
                }
                if(lane < rows) __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv + row), x + row);
                return;
            }
            double* sv = bwd_tile_lds;
            auto* sc = reinterpret_cast<index_int_t*>(sv + k * tile_rows);
            const size_t diagonal = size_t(tag) * m + first;
            if(__builtin_amdgcn_readfirstlane(threadIdx.x) == 0)
            {
                copy_rectangle(sv, val + diagonal + m, m, rows, k);
                copy_rectangle(sc, col + diagonal + m, m, rows, k);
                __builtin_amdgcn_s_wait_tensorcnt(0);
            }
            __syncthreads(); // producer has drained both descriptors before consumers enter
            if(lane < rows)
                sweep_row<S, true>(sc + lane, sv + lane, rows, first + lane, offset, m, k,
                                   keep, first_changed, val + diagonal + lane, inv, sums, x);
            return;
        }
    }
#endif
    if(lane >= rows) return;
    const int row = first + lane;
    // Mixed tile: each lane uses its own diagonal, exactly as the stock sweep.
    const int d = tag < 0 ? __builtin_nontemporal_load(diag_idx + row) : tag;
    const size_t diagonal = size_t(d) * m + row;
    sweep_row<S, false>(col + diagonal + m, val + diagonal + m, m, row, offset, m, k,
                        keep, first_changed, val + diagonal, inv, sums, x);
}

template <Sweep S, bool TDM, int K = -1, int KEEP = -1, bool PIPE = false>
static void dispatch(int i, const SparseMatrix& A, Vector& x, const signed char* tags)
{
    const int k = A.upper_len[i];
    const int keep = S == Sweep::keep ? A.upper_keep[i] : 0;
    const size_t lds = TDM ? size_t((PIPE ? 16 : k) * tile_rows) * (sizeof(double) + sizeof(index_int_t)) : 0;
    backward128<S, TDM, K, KEEP, PIPE><<<tile_count(A.sizes[i]), tile_rows, lds, stream_interior>>>(
        A.localNumberOfRows, A.sizes[i], A.offsets[i], k, keep, A.first_changed,
        tags, A.diag_idx, A.ell_col_ind, A.ell_val, A.inv_diag, A.lower_sum, x.d_values);
    HIP_CHECK(hipGetLastError());
}

template <Sweep S, int K, int KEEP>
static void fixed(int i, const SparseMatrix& A, Vector& x, const signed char* tags, bool tdm, bool pipe)
{
    if(!tdm) dispatch<S, false, K, KEEP>(i, A, x, tags);
    else if(pipe) dispatch<S, true, K, KEEP, true>(i, A, x, tags);
    else dispatch<S, true, K, KEEP>(i, A, x, tags);
}

template <Sweep S>
static bool launch(int i, const SparseMatrix& A, Vector& x)
{
    auto* plan = A.backwardTiles();
    if(!plan || plan->start[i] < 0) return false;
    const auto* tags = plan->diag + plan->start[i];
    static const int schedule = [] {
        const char* s = std::getenv("HPCG_BWD_SCHEDULE");
        return s && !std::strcmp(s,"pipe") ? 2 : s && !std::strcmp(s,"fixed") ? 1 : 0;
    }();
    if(schedule) {
        const int k = A.upper_len[i];
        const int keep = S == Sweep::keep ? A.upper_keep[i] : 0;
        // These are observed loop bounds, not assumed matrix structure.
        // Other bounds still use the general kernel below.
#define HPCG_BWD_FIXED(K, KEEP) \
        if(k == K && keep == KEEP) { fixed<S, K, KEEP>(i, A, x, tags, plan->use_tdm, schedule==2); return true; }
        if constexpr(S == Sweep::keep) {
            HPCG_BWD_FIXED(26,18) HPCG_BWD_FIXED(24,20) HPCG_BWD_FIXED(14,12)
            HPCG_BWD_FIXED(16,14) HPCG_BWD_FIXED(10,6) HPCG_BWD_FIXED(10,8)
        } else {
            HPCG_BWD_FIXED(26,0) HPCG_BWD_FIXED(24,0) HPCG_BWD_FIXED(14,0)
            HPCG_BWD_FIXED(16,0) HPCG_BWD_FIXED(10,0)
        }
#undef HPCG_BWD_FIXED
    }
    if(plan->use_tdm) dispatch<S, true>(i, A, x, tags);
    else dispatch<S, false>(i, A, x, tags);
    return true;
}
} // namespace bwd_experiment

#undef HPCG_BWD_TDM_DEVICE
#endif
