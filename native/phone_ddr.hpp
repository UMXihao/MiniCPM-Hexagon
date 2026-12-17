#pragma once
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace phone_resource {
// Optional OEM-exported accumulated DRAM bytes. A frequency, vote, gauge,
// instantaneous rate, or destructive/read-to-clear node is not a counter.
struct DdrCounters {
    struct Reading {
        std::array<uint64_t,2> values{};
        bool ok = false;
    };
    std::array<std::string,2> paths;
    int count = 0;

    static bool parse(const char * text, uint64_t & out) {
        if (!text || *text < '0' || *text > '9') return false;
        char * end = nullptr;
        errno = 0;
        const auto n = std::strtoull(text,&end,10);
        if (errno || end == text || end[std::strspn(end," \t\r\n")]) return false;
        out = n;
        return true;
    }
    Reading read() const {
        Reading result;
        for (int i = 0; i < count; ++i) {
            FILE * f = std::fopen(paths[i].c_str(),"r");
            if (!f) return result;
            char text[64];
            const auto n = std::fread(text,1,sizeof(text)-1,f);
            text[n] = 0;
            const bool ok = n < sizeof(text)-1 && !std::ferror(f) && std::strlen(text) == n
                         && parse(text, result.values[i]);
            std::fclose(f);
            if (!ok) return result;
        }
        result.ok = count > 0;
        return result;
    }
    bool delta(const Reading & a, const Reading & b, uint64_t & bytes) const {
        if (!count || !a.ok || !b.ok) return false;
        uint64_t total = 0;
        for (int i = 0; i < count; ++i) {
            if (b.values[i] < a.values[i]) return false;
            const auto diff = b.values[i] - a.values[i];
            if (diff > std::numeric_limits<uint64_t>::max() - total) return false;
            total += diff;
        }
        bytes = total;
        return true;
    }
    void configure(const char * input) {
        if (!input || !*input) return;
        std::string arg(input);
        const auto comma = arg.find(',');
        count = comma == std::string::npos ? 1 : 2;
        paths[0] = arg.substr(0,comma);
        if (count == 2) paths[1] = arg.substr(comma+1);
        for (int i = 0; i < count; ++i) {
            const auto & p = paths[i];
            if (p.compare(0,5,"/sys/") || p.find("..") != std::string::npos ||
                p.find_first_of(",\r\n") != std::string::npos || (i && p == paths[0]))
                throw std::runtime_error("invalid DDR byte counter path");
        }
        if (!read().ok) throw std::runtime_error("DDR byte counter is unreadable or not a decimal integer");
    }
};
} // namespace phone_resource
