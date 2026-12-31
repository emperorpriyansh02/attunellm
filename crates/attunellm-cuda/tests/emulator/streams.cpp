// The operations on residual streams (streams.cu), as tests/emulated.rs asks
// for them: which, its numbers, and its buffers, the one it writes last.
#include KERNELS

#include "runtime.h"

#include "arrays.h"

int main(int argc, char** argv) {
    FILE* from = fopen(argv[1], "rb");
    FILE* to = fopen(argv[2], "wb");
    Words n, buf[6];
    while (read_words(from, n)) {
        for (int i = 0; i < n.i()[1]; ++i)
            if (!read_words(from, buf[i])) return 2;
        const int* a = n.i() + 2;
        const float eps = 1e-6f;
        int status = -1;
        Words* out = &buf[n.i()[1] - 1];
        Words* more = nullptr;
        switch (n.i()[0]) {
            case 0: status = atl_stream_norm(buf[0].f(), a[0], a[1], buf[1].f(), eps, a[2], out->f()); break;
            case 1:
                status = atl_add_streams(out->f(), buf[0].f(), buf[1].f(), a[3], a[4], a[0], a[1], nullptr, eps, a[2],
                                         nullptr);
                break;
            case 2:
                status = atl_add_streams(buf[3].f(), buf[0].f(), buf[1].f(), a[3], a[4], a[0], a[1], buf[2].f(), eps,
                                         a[2], out->f());
                more = &buf[3];
                break;
            case 3: status = atl_stream_rank(buf[0].f(), a[3], a[4], a[0], a[2], out->f()); break;
            case 4: status = atl_mix_streams(buf[0].f(), buf[1].f(), a[0], a[1], a[2], out->f()); break;
            case 5:
                status = atl_gate_streams(buf[0].f(), buf[1].f(), buf[2].f(), a[0], a[1], a[2], out->f());
                break;
            case 6:
                status = atl_add_causal_conv1d(buf[0].f(), buf[1].f(), a[0], a[1], a[3], buf[2].u(),
                                               static_cast<int>(buf[2].at.size()) / 4, a[4], a[2], buf[3].f(),
                                               out->f());
                more = &buf[3];
                break;
        }
        if (status != 0) return printf("operation %d: status %d\n", n.i()[0], status), 1;
        write_words(to, *out);
        if (more != nullptr) write_words(to, *more);
    }
    return fclose(to);
}
