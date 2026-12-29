// Runs the delta rule's kernels of KERNELS (deltanet.cu, rewritten for the
// emulator by tests/emulated.rs) twice over the same steps, its matrices in
// floats and in halves: the floats are checked against the CPU on a GPU
// (tests/qwen35.rs), and the halves must stay by them.
#include KERNELS

#include "runtime.h"

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    constexpr int DK = 32, DV = 64, NK = 2, NV = 6, SLOTS = 2, ROWS = 40;
    constexpr int CONV = 2 * NK * DK + NV * DV, IN = CONV + NV * DV + 2 * NV;
    constexpr size_t MORE = NV * (PENDING_HEAD + PENDING * (DK + DV)), M = NV * DK * DV;
    std::vector<float> full(SLOTS * (M + MORE), 0.5f), half(SLOTS * (M / 2 + MORE), 0.5f), a_log(NV), dt_bias(NV);
    for (float& x : a_log) x = 0.3f * normal(rng) - 2.0f;  // a decay near 1, as a trained model's
    for (float& x : dt_bias) x = 0.3f * normal(rng);
    double worst = 0;
    int wrong = 0, steps = 0;
    // (slot 0's rows, slot 1's, whether they start): prompts, then a token each.
    std::vector<std::array<unsigned, 3>> plan = {{37, 1, 1}, {1, 2, 0}};
    plan.insert(plan.end(), 45, {1, 1, 0});
    plan.push_back({20, 1, 0});
    plan.insert(plan.end(), 12, {1, 1, 0});
    for (const auto& [n0, n1, fresh] : plan) {
        const unsigned spans[] = {0, n0, 0, fresh, n0, n1, 1, fresh};
        const int rows = n0 + n1;
        std::vector<float> conv(rows * CONV), input(rows * IN), a(rows * NV * DV, NAN), b(rows * NV * DV, NAN);
        for (float& x : conv) x = normal(rng);
        for (float& x : input) x = normal(rng);
        for (int h : {0, 1}) {
            const int status = atl_gated_delta_rule(conv.data(), input.data(), IN, NK, NV, DK, DV, 0, a_log.data(),
                                                    dt_bias.data(), spans, 2, SLOTS, rows, n0 == 1 && n1 == 1, h,
                                                    (h ? half : full).data(), (h ? b : a).data());
            if (status != 0) return 2;
        }
        double off = 0, all = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            off += (a[i] - b[i]) * (a[i] - b[i]);
            all += a[i] * a[i];
        }
        const double share = sqrt(off / all);
        if (!(share <= worst)) worst = share;
        wrong += !(share < 1e-3);
        ++steps;
    }
    printf("%d steps, the furthest off by %.1e, %d wrong\n", steps, worst, wrong);
    return wrong != 0;
}
