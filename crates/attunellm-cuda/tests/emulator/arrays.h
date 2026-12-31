// What a test sends a program and gets back: arrays of 4-byte words, each
// after its length.
#pragma once
#include <vector>

struct Words {
    std::vector<unsigned> at;
    float* f() { return reinterpret_cast<float*>(at.data()); }
    int* i() { return reinterpret_cast<int*>(at.data()); }
    unsigned* u() { return at.data(); }
};

inline bool read_words(FILE* from, Words& w) {
    unsigned n;
    if (fread(&n, 4, 1, from) != 1) return false;
    w.at.resize(n);
    return fread(w.at.data(), 4, n, from) == n;
}

inline void write_words(FILE* to, const Words& w) {
    const unsigned n = w.at.size();
    fwrite(&n, 4, 1, to);
    fwrite(w.at.data(), 4, n, to);
}
