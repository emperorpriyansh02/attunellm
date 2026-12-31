// The indexer's kernels (blocks.cu), as tests/emulated.rs asks for them.
#include KERNELS

#include "runtime.h"

#include "arrays.h"

int main(int argc, char** argv) {
    FILE* from = fopen(argv[1], "rb");
    FILE* to = fopen(argv[2], "wb");
    Words n, reals, qk, weight, positions, cache;
    while (read_words(from, n)) {
        Words* all[] = {&reals, &qk, &weight, &positions, &cache};
        for (Words* w : all)
            if (!read_words(from, *w)) return 2;
        // width, heads, dim, rotary, block, picks, rows, halves
        const int* a = n.i() + 1;
        const float eps = reals.f()[0], theta = reals.f()[1];
        int status;
        if (n.i()[0] == 0) {
            Words touches, entries, sums;
            if (!read_words(from, touches) || !read_words(from, entries) || !read_words(from, sums)) return 2;
            status = atl_index_keys(qk.f(), a[0], a[2], a[3], a[4], weight.f(), eps, theta, positions.u(), a[6],
                                    touches.u(), entries.u(), static_cast<int>(entries.at.size()), a[8], sums.f(),
                                    cache.u(), a[7]);
            write_words(to, cache);
            write_words(to, sums);
        } else {
            Words pages, lens, tiles, table, own_lens;
            if (!read_words(from, pages) || !read_words(from, lens) || !read_words(from, tiles)) return 2;
            const int stride = a[10];
            std::vector<float> scores(static_cast<size_t>(std::min(a[6], 256)) * stride, NAN);
            table.at.assign(static_cast<size_t>(a[6]) * (a[5] + 1), 0);
            own_lens.at.assign(a[6], ~0u);
            status = atl_pick_blocks(qk.f(), a[0], a[1], a[2], a[3], a[4], a[5], weight.f(), eps, theta,
                                     positions.u(), cache.u(), a[7], pages.u(), a[8], a[9], lens.u(), a[6], tiles.u(),
                                     static_cast<int>(tiles.at.size()) / 2, scores.data(), stride, table.u(),
                                     own_lens.u());
            write_words(to, table);
            write_words(to, own_lens);
        }
        if (status != 0) return printf("status %d\n", status), 1;
    }
    return fclose(to);
}
