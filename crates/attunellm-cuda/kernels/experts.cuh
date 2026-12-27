// What the kernels that multiply by experts' matrices share: moe.cu for f16
// and f32, packed.cu for quantized ones.

#ifndef ATTUNELLM_EXPERTS_CUH
#define ATTUNELLM_EXPERTS_CUH

// As attunellm-core's moe.rs has them.
constexpr int EXPERT_TILE = 8;
constexpr int TILE_FIELDS = 3;
constexpr int MAX_EXPERTS = 1024;

// Zeroed counters of the pairs an expert has, then its next free pair: made
// once in atl_init, so graphs may hold their address.
extern unsigned int* g_expert_counts;
int experts_init(void);

// Tile `i`: up to EXPERT_TILE pairs of one expert (none past the last tile).
struct ExpertTile {
    unsigned int expert;
    int first;
    int count;
    __device__ __forceinline__ ExpertTile(const unsigned int* tiles, int i, int experts, int pairs) {
        const unsigned int* t = tiles + static_cast<size_t>(TILE_FIELDS) * i;
        expert = t[0];
        first = static_cast<int>(t[1]);
        count = static_cast<int>(t[2]);
        // Never outside the buffers, whatever the picks were made for.
        if (expert >= static_cast<unsigned int>(experts) || first + count > pairs) count = 0;
    }
};

#endif
