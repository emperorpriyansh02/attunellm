// Runs the attention kernels of KERNELS (attention.cu, rewritten for the
// emulator by tests/emulated.rs) against sums in f64, with an int8 cache. A
// window of RANGED gives each row a range of its own (around it, to the end of
// its picture, one token), as embedders and pictures have.
#include KERNELS

#include "runtime.h"

struct Shape {
    int heads, kv_heads, dim, window;
    float scale;
};

constexpr int RANGED = -1;

int main() {
    g_sms = 16;
    g_flash_tickets = static_cast<unsigned*>(calloc(1 << 20, sizeof(unsigned)));
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1.7f, 1.7f);
    constexpr int PAGE = 16, MAX_PAGES = 32;
    const unsigned own[] = {3, 7, 1, 9, 5, 2, 8, 6};
    // Gemma 4 12B's two kinds of layers, Qwen3-4B's, Qwen3.6 27B's, and
    // query groups that flash-decode cuts in 2, 3 and 1.
    const Shape shapes[] = {{16, 8, 256, 40, 1.0f}, {16, 1, 512, 0, 1.0f}, {32, 8, 128, 0, 0.0f}, {24, 4, 256, 0, 0.0f},
                            {32, 2, 64, 0, 0.0f},   {12, 1, 512, 40, 1.0f}, {8, 4, 512, 0, 1.0f},
                            {16, 8, 256, RANGED, 1.0f}, {32, 8, 128, RANGED, 0.0f}, {12, 1, 512, RANGED, 1.0f}};
    int cases = 0, wrong = 0;
    for (const Shape& s : shapes)
        // Rows of a prompt from its start, and of texts long enough to split.
        for (auto [rows, before] : {std::pair{1, 0}, {16, 0}, {25, 0}, {45, 0}, {69, 0}, {3, 118}}) {
            const int kv_dim = s.kv_heads * s.dim, q_dim = s.heads * s.dim, slots = 10 * PAGE;
            const float scale = s.scale > 0.0f ? s.scale : 1.0f / sqrtf(s.dim);
            std::vector<float> q(rows * q_dim), k_unit(slots * s.kv_heads), v_unit(slots * s.kv_heads);
            std::vector<signed char> k(slots * kv_dim), v(slots * kv_dim);
            for (float& x : q) x = uniform(rng);
            for (float& x : k_unit) x = 0.12f / 127;
            for (float& x : v_unit) x = 1.7f / 127;
            for (auto* codes : {&k, &v})
                for (signed char& c : *codes) c = static_cast<signed char>(rng() % 255 - 127);
            std::vector<unsigned> table(rows * MAX_PAGES), lens(rows), tiles;
            std::vector<int> firsts(rows);
            if (s.window == RANGED) lens.resize(2 * rows);
            for (int r = 0; r < rows; ++r) {
                const int at = before + r, all = before + rows;
                lens[r] = at + 1;
                firsts[r] = max(0, s.window > 0 ? at + 1 - s.window : 0);
                if (s.window == RANGED) {
                    const int reach[][2] = {{max(0, at - 20), min(all, at + 21)}, {0, all}, {at, at + 1}};
                    firsts[r] = lens[rows + r] = reach[r / 7 % 3][0];
                    lens[r] = reach[r / 7 % 3][1];
                }
                std::copy(own, own + 8, &table[r * MAX_PAGES]);
            }
            for (int r = 0; r < rows; r += 64) tiles.insert(tiles.end(), {unsigned(r), unsigned(min(64, rows - r))});
            std::vector<double> want(rows * q_dim);
            for (int r = 0; r < rows; ++r)
                for (int h = 0; h < s.heads; ++h) {
                    const int last = int(lens[r]) - 1, first = firsts[r];
                    std::vector<double> score(last + 1);
                    double most = -INFINITY, sum = 0;
                    auto slot = [&](int t) {
                        return size_t(own[t / PAGE] * PAGE + t % PAGE) * s.kv_heads + h / (s.heads / s.kv_heads);
                    };
                    for (int t = first; t <= last; ++t) {
                        for (int d = 0; d < s.dim; ++d)
                            score[t] += double(q[(r * s.heads + h) * s.dim + d]) * k[slot(t) * s.dim + d];
                        score[t] *= k_unit[slot(t)] * scale;
                        most = max(most, score[t]);
                    }
                    for (int t = first; t <= last; ++t) sum += score[t] = exp(score[t] - most);
                    for (int t = first; t <= last; ++t)
                        for (int d = 0; d < s.dim; ++d)
                            want[(r * s.heads + h) * s.dim + d] +=
                                score[t] / sum * v[slot(t) * s.dim + d] * v_unit[slot(t)];
                }
            const Int8Cache keys{k.data(), k_unit.data(), log2_of(s.dim), 0};
            const Int8Cache values{v.data(), v_unit.data(), log2_of(s.dim), 0};
            // split-KV, flash-decode, batch-decode, tensor-decode and tensor-prefill.
            for (int kernel : {2, 4, 5, 6, 7}) {
                if (kernel == 6 && (s.dim == 512 || s.heads / s.kv_heads > FLASH_MAX_GROUP)) continue;
                if (kernel != 7 && rows > 25) continue;  // a row a block, all alike
                const int splits = MAX_PAGES * PAGE / (kernel == 2 ? SPLIT_KEYS : FLASH_KEYS);
                std::vector<float> scratch(size_t(rows) * s.heads * splits * (s.dim + 2), NAN);
                std::vector<float> got(rows * q_dim, NAN);
                const int status = paged_attention(
                    q.data(), keys, values, table.data(), lens.data(), tiles.data(), scratch.data(), got.data(), s.heads,
                    s.kv_heads, s.dim, PAGE, MAX_PAGES, rows, kernel, splits, int(tiles.size() / 2), 64, s.window, 0.0f,
                    s.scale);
                double worst = 0;
                for (int r = 0; r < rows; ++r) {
                    double off = 0, all = 0;
                    for (int d = r * q_dim; d < (r + 1) * q_dim; ++d) {
                        off += (got[d] - want[d]) * (got[d] - want[d]);
                        all += want[d] * want[d];
                    }
                    const double share = sqrt(off / all);
                    if (!(share <= worst)) worst = share;
                }
                ++cases;
                // Tensor-prefill's weights are halves beside codes.
                if (status == 0 && worst < (kernel == 7 ? 5e-4 : 1e-5)) continue;
                ++wrong;
                printf("kernel %d, %d/%d heads of %d, %d rows after %d: status %d, off by %g\n", kernel, s.heads,
                       s.kv_heads, s.dim, rows, before, status, worst);
            }
        }
    printf("%d cases, %d wrong\n", cases, wrong);
    return wrong != 0;
}
