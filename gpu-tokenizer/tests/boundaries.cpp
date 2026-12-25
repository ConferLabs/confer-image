// Exercise device predicates against the tokenizer expressions without a GPU.
// Test input is valid UTF-8, one document without added tokens.
#include <numeric>
#include <vector>
#include "case_rules.cuh"
#include "span_rules.cuh"

// Compare the bucket search against known span lengths, including a final
// span without a trailing boundary. Keep each probe away from position zero.
extern "C" bool check_span(uint32_t length) {
    const uint32_t start = 3;
    const uint32_t end = start + length;
    std::vector<uint32_t> flags(end + 2), prefix(flags.size());
    flags[0] = flags[start] = flags[end] = flags[end + 1] = 1;
    std::exclusive_scan(flags.begin(), flags.end(), prefix.begin(), 0u);

    for (uint32_t n = end; n <= end + 2; ++n) {
        if (gbpe::pretok_next_boundary(flags.data(), prefix.data(), start, n) != end)
            return false;
    }

    return true;
}

extern "C" void boundaries(const uint32_t* cp, uint32_t n, gbpe::PretokKind kind, bool marks,
                           uint32_t* result) {
    using namespace gbpe;
    const bool spans = kind == PretokKind::NumberCjkSpans;
    const bool han = kind == PretokKind::HanSplit;
    const bool cased = han || kind == PretokKind::CaseSplit;
    std::vector<uint8_t> lead(n), classes(n);
    std::vector<uint32_t> doc(n), digits(n), starts(n);

    for (uint32_t i = 0; i < n; ++i) {
        lead[i] = cp[i] < 128 ? cp[i] : 0xff;
        if (folds_long_s(kind) && cp[i] == 0x17f)
            lead[i] = 's';
        classes[i] =
            marks && (unicode_properties(cp[i]) & GBPE_WB_M) ? CLS_L : character_class(cp[i]);
        digits[i] = i && classes[i] == CLS_N && classes[i - 1] == CLS_N ? digits[i - 1] : i;
        if (spans) {
            auto seed = span_seed(i, cp, classes.data(), digits.data(), doc.data());
            starts[i] = i && !seed ? starts[i - 1] : seed;
        } else if (cased) {
            starts[i] = case_flags(cp, classes.data(), doc.data(), i, han);
        }
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (spans) {
            result[i] = span_boundary(i, cp, starts.data(), n);
        } else if (cased) {
            if (starts[i] & CUT)
                scan_case_run(cp, starts.data(), n, result, han, i);
        } else {
            const WordInput words{classes.data(), lead.data(), digits.data(), doc.data(), &n};
            if (kind == PretokKind::GPT2)
                result[i] = words.boundary<PretokKind::GPT2>(i);
            else if (kind == PretokKind::DigitTriplets)
                result[i] = words.boundary<PretokKind::DigitTriplets>(i);
            else
                result[i] = words.boundary<PretokKind::SingleDigit>(i);
        }
    }
}
