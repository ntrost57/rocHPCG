// Private to ComputeSYMGS.cpp; included after kernel_forward_sweep_0_branchfree
// so the direct128 control launches the original kernel at the same block size.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Independent of the SpMV build option: its direct-load baseline can be used
// while measuring this forward-sweep experiment.
#if defined(__HIP_PLATFORM_AMD__) && defined(__has_include) && defined(__has_builtin)
#if __has_include(<hip/amd_detail/amd_gfx1250_TDM.h>)
#define HPCG_FWD_TDM_DESCRIPTOR
#if (defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx12_5_generic__)) && \
    __has_builtin(__builtin_amdgcn_tensor_load_to_lds) && __has_builtin(__builtin_amdgcn_s_wait_tensorcnt)
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#define HPCG_FWD_TDM_DEVICE
#endif
#endif
#endif

namespace hpcg_fwd_tdm
{
constexpr unsigned tile_rows = 128;
enum class Mode { off, direct128, tdm, single };

#ifdef HPCG_FWD_TDM_DESCRIPTOR
// A host with the descriptor header can still load a code object compiled
// without the two TDM builtins. Do not select its empty device kernel.
static __device__ __constant__ bool fwd_tdm_compiled =
#ifdef HPCG_FWD_TDM_DEVICE
    sizeof(index_int_t) == sizeof(uint32_t);
#else
    false;
#endif

#ifdef HPCG_FWD_TDM_DEVICE
template<int SLOTS>
struct alignas(128) FwdPanel
{
    double      val[SLOTS * tile_rows];
    index_int_t col[SLOTS * tile_rows];
};

template<typename T>
__device__ __forceinline__ void load_rectangle(T* dst, const T* src, unsigned m,
                                               unsigned rows, unsigned slots)
{
    constexpr unsigned words = sizeof(T) / sizeof(uint32_t);
    gfx1250_TDM_GROUP0 addr{};
    addr.globalAddr(reinterpret_cast<uintptr_t>(src));
    addr.ldsAddr(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)));
    gfx1250_TDM_GROUP1 shape{};
    shape.dataSize(2); // dwords: FP64 values are copied bit-for-bit
    shape.tensorDim0(rows * words);
    shape.tileDim0(rows * words);
    shape.tensorDim1(slots);
    shape.tileDim1(slots);
    // As in the PR's SpMV: source pitch is in dwords, and a tail packs
    // only its live rows in LDS. m <= INT_MAX so the pitch fits in 32 bits.
    shape.m_tensor_dim0_stride_lo = m * words;
    const __hip_uint32x4 zero4{};
    const __hip_uint32x8 zero8{};
    __builtin_amdgcn_tensor_load_to_lds(addr.m_bitfield, shape.m_bitfield, zero4, zero4, zero8, 0);
}

template<int SLOTS>
__device__ __forceinline__ void load_panel(FwdPanel<SLOTS>& panel, const index_int_t* col,
                                           const double* val, unsigned m, unsigned rows,
                                           unsigned slots)
{
    if(__builtin_amdgcn_readfirstlane(threadIdx.x) == 0) // one producer wave
    {
        load_rectangle(panel.val, val, m, rows, slots);
        load_rectangle(panel.col, col, m, rows, slots);
    }
}
#endif

template<int LEN, int SLOTS>
__global__ __launch_bounds__(tile_rows)
void kernel_forward_tdm(unsigned m, unsigned nrow, index_int_t offset,
                        const index_int_t* __restrict__ col, const double* __restrict__ val,
                        const index_int_t* __restrict__ diag_idx, const double* __restrict__ inv_diag,
                        const double* __restrict__ rhs, double* __restrict__ y)
{
#ifdef HPCG_FWD_TDM_DEVICE
    static_assert(LEN >= 16 && LEN <= 26 && SLOTS <= LEN);
    constexpr int count = (LEN + SLOTS - 1) / SLOTS;
    __shared__ FwdPanel<SLOTS> panels[count == 1 ? 1 : 2];
    const unsigned start = blockIdx.x * tile_rows;
    const unsigned rows = min(tile_rows, nrow - start);
    const unsigned first = offset + start;
    const unsigned lane = threadIdx.x, row = first + lane;

    load_panel(panels[0], col + first, val + first, m, rows, SLOTS);
    double sum = 0.0;
    index_int_t diag = 0;
    if(lane < rows)
    {
        sum = __builtin_nontemporal_load(rhs + row);
        diag = __builtin_nontemporal_load(diag_idx + row);
    }
#pragma unroll
    for(int p = 0; p < count; ++p)
    {
        // All waves rendezvous after the producer drains its copies and before
        // it reuses a panel read in the previous iteration. Tail lanes join too.
        __builtin_amdgcn_s_wait_tensorcnt(0);
        __syncthreads();
        if(p + 1 < count)
        {
            const int next_slot = (p + 1) * SLOTS;
            const size_t next = first + size_t(next_slot) * m;
            load_panel(panels[(p + 1) % 2], col + next, val + next, m, rows,
                       min(SLOTS, LEN - next_slot));
        }
        if(lane < rows)
        {
#pragma unroll
            for(int s = 0; s < SLOTS; ++s)
            {
                const int slot = p * SLOTS + s;
                if(slot < LEN)
                {
                    const unsigned idx = s * rows + lane;
                    const index_int_t c = panels[p % 2].col[idx];
                    const double v = panels[p % 2].val[idx];
                    // Same ordered FP64 recurrence as the direct kernel. Keep
                    // y live in global memory and exclude every off-rank column.
                    const bool valid = slot < diag && c >= 0 && c < offset;
                    const double prod = fma(-v, y[valid ? c : row], sum);
                    sum = valid ? prod : sum;
                }
            }
        }
    }
    if(lane < rows)
        __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
#endif
}
#endif

static Mode selected_mode()
{
    static const Mode requested = [] {
        const char* value = std::getenv("HPCG_FWD_TDM");
        if(value && std::strcmp(value, "direct128") == 0) return Mode::direct128;
        if(value && std::strcmp(value, "tdm") == 0) return Mode::tdm;
        if(value && std::strcmp(value, "single") == 0) return Mode::single;
        return Mode::off;
    }();
    if(requested == Mode::off) return Mode::off;

    static thread_local int cached_device = -1;
    static thread_local Mode cached_mode = Mode::off;
    int device;
    HIP_CHECK(hipGetDevice(&device));
    if(device != cached_device)
    {
        cached_mode = Mode::off;
        if(ArchStartsWith("gfx1250"))
        {
            if(requested == Mode::direct128)
                cached_mode = requested;
#ifdef HPCG_FWD_TDM_DESCRIPTOR
            else
            {
                bool available;
                HIP_CHECK(hipMemcpyFromSymbol(&available, HIP_SYMBOL(fwd_tdm_compiled), sizeof(available)));
                if(available) cached_mode = requested;
            }
#endif
        }
        cached_device = device;
    }
    return cached_mode;
}

template<int LEN>
static void launch_len(Mode mode, int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    const unsigned blocks = (A.sizes[i] - 1) / tile_rows + 1;
    const auto m = A.localNumberOfRows;
    const auto n = A.sizes[i], offset = A.offsets[i];
    if(mode == Mode::direct128)
        kernel_forward_sweep_0_branchfree<tile_rows, LEN><<<blocks, tile_rows, 0, stream_interior>>>(
            m, n, offset, A.ell_col_ind, A.ell_val, A.diag_idx, A.inv_diag, r.d_values, x.d_values);
#ifdef HPCG_FWD_TDM_DESCRIPTOR
    else if(mode == Mode::single)
        kernel_forward_tdm<LEN, LEN><<<blocks, tile_rows, 0, stream_interior>>>(
            m, n, offset, A.ell_col_ind, A.ell_val, A.diag_idx, A.inv_diag, r.d_values, x.d_values);
    else
        kernel_forward_tdm<LEN, 8><<<blocks, tile_rows, 0, stream_interior>>>(
            m, n, offset, A.ell_col_ind, A.ell_val, A.diag_idx, A.inv_diag, r.d_values, x.d_values);
#endif
}

static bool try_launch(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    const Mode mode = selected_mode();
    if(mode == Mode::off || A.sizes[i] <= 0 || A.localNumberOfRows > INT_MAX) return false;
    switch(A.lower_len[i])
    {
#define HPCG_FWD_TDM_CASE(LEN) case LEN: launch_len<LEN>(mode, i, A, r, x); return true;
        HPCG_FWD_TDM_CASE(16) HPCG_FWD_TDM_CASE(17) HPCG_FWD_TDM_CASE(18)
        HPCG_FWD_TDM_CASE(19) HPCG_FWD_TDM_CASE(20) HPCG_FWD_TDM_CASE(21)
        HPCG_FWD_TDM_CASE(22) HPCG_FWD_TDM_CASE(23) HPCG_FWD_TDM_CASE(24)
        HPCG_FWD_TDM_CASE(25) HPCG_FWD_TDM_CASE(26)
#undef HPCG_FWD_TDM_CASE
    }
    return false;
}
} // namespace hpcg_fwd_tdm

#undef HPCG_FWD_TDM_DEVICE
#undef HPCG_FWD_TDM_DESCRIPTOR
